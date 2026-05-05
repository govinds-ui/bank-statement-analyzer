import pandas as pd
import numpy as np
import re
import os
import pdfplumber
from datetime import datetime
import pytesseract                           
from pdf2image import convert_from_path      
from io import StringIO
import json
import sys

class BankStatementAnalyzer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        
        # Load all JSON configurations at initialization
        with open('categories.json', 'r') as file:
            self.categories = json.load(file)
            
        with open('column_mapping.json', 'r') as file:
            self.column_mapping = json.load(file)
            
        # Create a dynamic set of keywords for header detection
        self.header_keywords = set([k.lower() for k in self.column_mapping.keys()] + 
                                   [v.lower() for v in self.column_mapping.values()])

    # ==========================================
    # PHASE 1: Document Ingestion & Verification
    # ==========================================
    def ingest_document(self):
        ext = os.path.splitext(self.file_path)[1].lower()
        print(f"Phase 1: Ingesting {ext} document...")
        
        def is_target_header(text):
            text = text.lower()
            return sum(1 for kw in self.header_keywords if kw in text) >= 3
            
        if ext == '.csv':
            self.df = pd.read_csv(self.file_path)
            
        elif ext == '.pdf':
            extracted_data = []
            capture_mode = False
            
            # 1. Attempt Native Digital PDF Extraction
            with pdfplumber.open(self.file_path) as pdf:
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        first_row_text = " ".join([str(cell) for cell in table[0] if cell])
                        if is_target_header(first_row_text):
                            capture_mode = True
                        if capture_mode:
                            if extracted_data and table[0] == extracted_data[0]:
                                extracted_data.extend(table[1:])
                            else:
                                extracted_data.extend(table)
            
            if extracted_data:
                print("✅ Native PDF table found.")
                self.df = pd.DataFrame(extracted_data[1:], columns=extracted_data[0])
                
            else:
                # 2. OCR Fallback for Scanned PDFs - MULTI-TABLE PARSING
                print("Initiating Multi-table OCR parsing...")
                images = convert_from_path(self.file_path)
                ocr_text = ""
                for img in images:
                    ocr_text += pytesseract.image_to_string(img, config='--psm 6') 
                
                # THE SQUASHED LINE FIX
                ocr_text = re.sub(r'\|\s*(\d{1,2}\s*[a-zA-Z]{3})', r'\n\1', ocr_text)
                lines = ocr_text.split('\n')
                
                parsed_rows = []
                current_row = None
                capture_mode = False 
                
                expected_number_order = ['Running Balance', 'Credit', 'Debit'] 
                date_pattern = re.compile(r'^[^a-zA-Z0-9]*(\d{1,2})\s*([A-Za-z]{3})', re.IGNORECASE) 
                
                for line in lines:
                    line = line.strip()
                    
                    if not line or line == "SGD" or re.match(r'^[-_=]+$', line): 
                        continue
                    
                    # TURN SWITCH ON
                    if is_target_header(line):
                        capture_mode = True
                        line_lower = line.lower()
                        positions = {}
                        
                        for raw_col, std_col in self.column_mapping.items():
                            idx = line_lower.find(raw_col.lower())
                            if idx != -1:
                                if std_col not in positions:
                                    positions[std_col] = idx
                                else:
                                    positions[std_col] = min(positions[std_col], idx)
                                
                        if positions:
                            ordered_cols = sorted(positions.keys(), key=lambda k: positions[k])
                            expected_number_order = list(reversed(ordered_cols))
                        continue 
                    
                    # TURN SWITCH OFF
                    if capture_mode and ('total' in line.lower() or 'end of transaction' in line.lower()):
                        capture_mode = False
                        if current_row:
                            parsed_rows.append(current_row) 
                            current_row = None
                        continue 
                        
                    # PARSE DATA
                    if capture_mode:
                        match = date_pattern.match(line)
                        if match:
                            if current_row:
                                parsed_rows.append(current_row) 
                                
                            date_str = f"{match.group(1).zfill(2)} {match.group(2).title()}"
                            rest_of_line = line[match.end():].strip()
                            parts = rest_of_line.split()
                            
                            numbers = []
                            while len(parts) > 0:
                                last_part = parts[-1].replace(',', '')
                                if re.match(r'^-?\d+\.\d{2}$', last_part):
                                    numbers.insert(0, parts.pop())
                                else:
                                    break
                                    
                            description = " ".join(parts)
                            
                            current_row = {
                                'Transaction Date': date_str,
                                'Description': description,
                                'Debit': '',             
                                'Credit': '',            
                                'Running Balance': '', 
                                'Raw_Amount': '' 
                            }
                            
                            for i in range(1, len(numbers) + 1):
                                if i <= len(expected_number_order):
                                    target_col = expected_number_order[i-1] 
                                    val = numbers[-i] 
                                    
                                    if target_col in current_row:
                                        current_row[target_col] = val
                                
                        elif current_row:
                            current_row['Description'] += f" {line}"
                            
                if current_row:
                    parsed_rows.append(current_row)
                    
                self.df = pd.DataFrame(parsed_rows)
                
                if self.df.empty:
                    print("⚠️ Headers found, but no data parsed. Manual review required.")

    # ==========================================
    # PHASE 2: Data Normalization & Structuring
    # ==========================================
    def normalize_schema(self, statement_year):
        print("Phase 2: Normalizing Schema and Deducing Amounts...")
        self.df = self.df.dropna(subset=['Transaction Date'])
        self.df = self.df.reset_index(drop=True)
        
        for col in ['Withdrawals', 'Deposits', 'Debit', 'Credit', 'Raw_Amount', 'Running Balance']:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).replace({r'\$': '', ',': '', ' ': ''}, regex=True)
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0.0)
                
        if 'Raw_Amount' in self.df.columns:
            self.df['Balance_Change'] = self.df['Running Balance'].diff().fillna(0.0)
            for idx, row in self.df.iterrows():
                if row.get('Raw_Amount', 0) > 0:
                    if row['Balance_Change'] > 0 or " CR " in str(row['Description']):
                        self.df.at[idx, 'Credit'] = row['Raw_Amount'] 
                    else:
                        self.df.at[idx, 'Debit'] = row['Raw_Amount']  
            self.df.drop(columns=['Raw_Amount', 'Balance_Change'], inplace=True, errors='ignore')

        self.df.rename(columns=self.column_mapping, inplace=True)
        self.df = self.df.dropna(subset=['Transaction Date'])
        
        self.df['Transaction Date'] = self.df['Transaction Date'].astype(str)
        self.df['Transaction Date'] = self.df['Transaction Date'].str.strip().replace(r'\s+', ' ', regex=True)

        mask = ~self.df['Transaction Date'].str.contains(r'\d{4}')
        self.df.loc[mask, 'Transaction Date'] = self.df.loc[mask, 'Transaction Date'] + f" {statement_year}"
        
        self.df['Transaction Date'] = pd.to_datetime(self.df['Transaction Date'], errors='coerce')
        self.df = self.df.dropna(subset=['Transaction Date'])
        self.df['Transaction Date'] = self.df['Transaction Date'].dt.strftime('%Y-%m-%d')
        
        self.df['Description'] = self.df['Description'].astype(str)
        self.df['Transaction Category'] = 'Uncategorized'

    # ==========================================
    # PHASE 3: Key Detail Extraction & Analysis
    # ==========================================
    def normalize_merchants(self):
        print("Phase 3.1: Normalizing Merchants...")
        def clean_string(desc):
            desc = re.sub(r'(ON\s)?\d{2}[/-]\d{2}', '', desc)
            desc = re.sub(r'(PURCHASE AUTHORIZED|POS DEBIT|ACH TRANS|WEB ID \d+)', '', desc, flags=re.IGNORECASE)
            return re.sub(r'\s+', ' ', desc).strip()
        self.df['Normalized Merchant'] = self.df['Description'].apply(clean_string)

    def categorize_logic(self):
        print("Phase 3.2: Applying Categorization Logic...")
        fixed_keywords = self.categories['fixed_keywords']
        discretionary_keywords = self.categories['discretionary_keywords']
        financial_keywords = self.categories['financial_keywords']
        
        def assign_category(merchant):
            merchant = merchant.lower()
            if any(word in merchant for word in fixed_keywords): return 'Fixed Costs'
            if any(word in merchant for word in discretionary_keywords): return 'Discretionary'
            if any(word in merchant for word in financial_keywords): return 'Financial'
            return 'Other'
            
        self.df['Transaction Category'] = self.df['Normalized Merchant'].apply(assign_category)

    def detect_anomalies(self):
        print("Phase 3.3: Detecting & Exporting Anomalies to JSON...")
        
        anomalies_output = {
            "duplicates": [],
            "large_one_off_debits": [],
            "subscription_spikes": []
        }
        
        self.df['Anomaly Flag'] = ""
        
        # --- 1. Duplicate Detection ---
        dupes = self.df.duplicated(subset=['Transaction Date', 'Normalized Merchant', 'Debit'], keep=False)
        duplicate_rows = self.df[dupes & (self.df['Debit'] > 0)]
        for _, row in duplicate_rows.iterrows():
            anomalies_output["duplicates"].append({
                "Date": row['Transaction Date'],
                "Merchant": row['Normalized Merchant'],
                "Category": row['Transaction Category'],
                "Amount": row['Debit']
            })
        self.df.loc[dupes & (self.df['Debit'] > 0), 'Anomaly Flag'] += " | Possible Duplicate"

        # --- 2. Large One-Off Debits ---
        total_spend = self.df['Debit'].sum()
        if total_spend > 0:
            threshold = total_spend * 0.20
            large_debits = self.df[self.df['Debit'] > threshold]
            for _, row in large_debits.iterrows():
                anomalies_output["large_one_off_debits"].append({
                    "Date": row['Transaction Date'],
                    "Merchant": row['Normalized Merchant'],
                    "Category": row['Transaction Category'],
                    "Amount": row['Debit'],
                    "Threshold_Exceeded": round(threshold, 2)
                })
            self.df.loc[self.df['Debit'] > threshold, 'Anomaly Flag'] += f" | Large Debit"

        # --- 3. Subscription Spikes ---
        is_debit = self.df['Debit'] > 0
        merchant_stats = self.df.groupby('Normalized Merchant')['Debit'].transform(lambda x: x[x > 0].median())
        merchant_counts = self.df.groupby('Normalized Merchant')['Debit'].transform(lambda x: x[x > 0].count())
        
        spike_mask = is_debit & (merchant_counts > 1) & (self.df['Debit'] > (merchant_stats * 1.5))
        spike_rows = self.df[spike_mask]
        
        for _, row in spike_rows.iterrows():
            median_val = self.df[(self.df['Normalized Merchant'] == row['Normalized Merchant']) & (self.df['Debit'] > 0)]['Debit'].median()
            anomalies_output["subscription_spikes"].append({
                "Date": row['Transaction Date'],
                "Merchant": row['Normalized Merchant'],
                "Category": row['Transaction Category'],
                "Amount": row['Debit'],
                "Typical_Amount": round(median_val, 2)
            })
        self.df.loc[spike_mask, 'Anomaly Flag'] += " | Subscription Spike Detected"

        # Cleanup flags for CSV
        self.df['Anomaly Flag'] = self.df['Anomaly Flag'].str.lstrip(' | ')
        
        # Export JSON
        with open('anomalies.json', 'w') as json_file:
            json.dump(anomalies_output, json_file, indent=4)
        print("✅ Anomalies written to anomalies.json")
            
    # ==========================================
    # EXECUTION PIPELINE
    # ==========================================
    def run_pipeline(self, statement_year=None):
        # Automatically infer current year if none is provided
        if not statement_year:
            statement_year = str(datetime.now().year)
            
        self.ingest_document()
        self.normalize_schema(statement_year=statement_year)
        self.normalize_merchants()
        self.categorize_logic()
        self.detect_anomalies()
        return self.df

# ==========================================
# USAGE EXAMPLE
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please enter a file path. Example: python script.py my_statement.pdf")
        sys.exit(1)
        
    file_path = sys.argv[1]
    analyzer = BankStatementAnalyzer(file_path)
    
    # You can leave parameters blank to auto-detect the year
    processed_df = analyzer.run_pipeline()
    
    processed_df.to_csv("processed_df.csv", index=False)
    print("✅ Processed data saved to processed_df.csv")