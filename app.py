import os
import sqlite3
import uuid
import numpy as np
import cv2
import json
import re
import PyPDF2
import pytesseract
from werkzeug.utils import secure_filename
from typing import Optional, Dict, Any
from flask import Flask, jsonify, request, send_file
from pathlib import Path
from pdf2image import convert_from_path
from PIL import Image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configuration
UPLOAD_FOLDER = 'uploads'
DATABASE_PATH = 'receipts.db'
ALLOWED_EXTENSIONS = {'pdf'}

# Ensure upload directory exists
Path(UPLOAD_FOLDER).mkdir(exist_ok=True)

class DatabaseManager:
    """Handles all database operations"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create receipt_file table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS receipt_file (
                id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                is_valid BOOLEAN DEFAULT FALSE,
                invalid_reason TEXT,
                is_processed BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create receipt table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS receipt (
                id TEXT PRIMARY KEY,
                file_id TEXT NOT NULL,
                purchased_at TIMESTAMP,
                merchant_name TEXT,
                total_amount REAL,
                tax_amount REAL,
                subtotal_amount REAL,
                payment_method TEXT,
                items TEXT,  -- JSON string for storing item details
                file_path TEXT NOT NULL,
                raw_text TEXT,  -- Store complete extracted text
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (file_id) REFERENCES receipt_file (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def insert_receipt_file(self, file_id: str, file_name: str, file_path: str) -> bool:
        """Insert new receipt file metadata"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO receipt_file (id, file_name, file_path)
                VALUES (?, ?, ?)
            ''', (file_id, file_name, file_path))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Database error: {e}")
            return False
    
    def update_validation_status(self, file_id: str, is_valid: bool, invalid_reason: str = None):
        """Update file validation status"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE receipt_file 
            SET is_valid = ?, invalid_reason = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (is_valid, invalid_reason, file_id))
        conn.commit()
        conn.close()
    
    def update_processing_status(self, file_id: str, is_processed: bool):
        """Update file processing status"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE receipt_file 
            SET is_processed = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        ''', (is_processed, file_id))
        conn.commit()
        conn.close()
    
    def insert_receipt(self, receipt_data: Dict[str, Any]) -> bool:
        """Insert extracted receipt data"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO receipt (
                    id, file_id, purchased_at, merchant_name, total_amount,
                    tax_amount, subtotal_amount, payment_method, items,
                    file_path, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                receipt_data['id'], receipt_data['file_id'], receipt_data.get('purchased_at'),
                receipt_data.get('merchant_name'), receipt_data.get('total_amount'),
                receipt_data.get('tax_amount'), receipt_data.get('subtotal_amount'),
                receipt_data.get('payment_method'), receipt_data.get('items'),
                receipt_data['file_path'], receipt_data.get('raw_text')
            ))
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Database error inserting receipt: {e}")
            return False
    
    def get_receipt_file(self, file_id: str) -> Optional[Dict]:
        """Get receipt file metadata"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM receipt_file WHERE id = ?', (file_id,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None
    
    def get_all_receipts(self) -> list:
        """Get all processed receipts"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('''
            SELECT r.*, rf.file_name, rf.created_at as file_created_at
            FROM receipt r
            JOIN receipt_file rf ON r.file_id = rf.id
            ORDER BY r.created_at DESC
        ''')
        rows = cursor.fetchall()
        conn.close()
        return [dict(row) for row in rows]
    
    def get_receipt_by_id(self, receipt_id: str) -> Optional[Dict]:
        """Get specific receipt by ID"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('''
            SELECT r.*, rf.file_name, rf.created_at as file_created_at
            FROM receipt r
            JOIN receipt_file rf ON r.file_id = rf.id
            WHERE r.id = ?
        ''', (receipt_id,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

class ReceiptProcessor:
    """Handles receipt processing and OCR"""
    
    @staticmethod
    def is_valid_pdf(file_path: str) -> tuple[bool, str]:
        """Validate if file is a valid PDF"""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                if len(pdf_reader.pages) == 0:
                    return False, "PDF contains no pages"
                return True, ""
        except Exception as e:
            return False, f"Invalid PDF format: {str(e)}"
        
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> str:
        """Extract text from PDF using OCR"""
        try:
            # Convert PDF to images
            images = convert_from_path(file_path, dpi=300)
            
            extracted_text = ""
            for i, image in enumerate(images):
                # Convert PIL image to numpy array for OpenCV processing
                img_array = np.array(image)
                
                # Preprocess image for better OCR
                img_array = ReceiptProcessor.preprocess_image(img_array)
                
                # Convert back to PIL Image
                processed_image = Image.fromarray(img_array)
                
                # Extract text using Tesseract
                text = pytesseract.image_to_string(processed_image, config='--psm 6')
                extracted_text += text + "\n"
            
            return extracted_text.strip()
        
        except Exception as e:
            print(f"OCR extraction error: {e}")
            # Fallback to PyPDF2 text extraction
            try:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                    return text.strip()
            except:
                return ""
            
    @staticmethod
    def preprocess_image(image: np.ndarray) -> np.ndarray:
        """Preprocess image for better OCR results"""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply adaptive threshold
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up the image
        kernel = np.ones((1, 1), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    @staticmethod
    def parse_receipt_data(text: str) -> Dict[str, Any]:
        """Parse extracted text to extract receipt information"""
        data = {}
        
        # Extract merchant name (usually at the top)
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if lines:
            data['merchant_name'] = lines[0][:100]  # Limit length
        
        # Extract date
        date_patterns = [
            r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',
            r'\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
            r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    date_str = match.group(1)
                    # Basic date parsing - you might want to use dateutil for more robust parsing
                    data['purchased_at'] = date_str
                    break
                except:
                    continue
        
        # Extract amounts
        amount_patterns = {
            'total_amount': [
                # r'total[:\s]*\$?(\d+\.?\d*)',
                # r'amount[:\s]*\$?(\d+\.?\d*)',
                # r'grand total[:\s]*\$?(\d+\.?\d*)'
                r'(?i)\btotal\b[:\s]*\$?\s*([\d,]+(?:\.\d{2})?)',
                r'(?i)\bamount\b[:\s]*\$?\s*([\d,]+(?:\.\d{2})?)',
                r'(?i)\bgrand total\b[:\s]*\$?\s*([\d,]+(?:\.\d{2})?)'
            ],
            'tax_amount': [
                # r'tax[:\s]*\$?(\d+\.?\d*)',
                # r'sales tax[:\s]*\$?(\d+\.?\d*)'
                r'(?i)\btax(?:es)?\b[:\s]*\$?\s*([\d,]+(?:\.\d{2})?)',
                r'(?i)\bsales tax\b[:\s]*\$?\s*([\d,]+(?:\.\d{2})?)'
            ],
            'subtotal_amount': [
                # r'subtotal[:\s]*\$?(\d+\.?\d*)',
                # r'sub total[:\s]*\$?(\d+\.?\d*)',
                # r'Subtotal[:\s]*\$?(\d+\.?\d*)'
                r'(?i)\bsub[\s\-]?total\b[:\s]*\$?\s*([\d,]+(?:\.\d{2})?)'
            ]
        }
        
        for field, patterns in amount_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    try:
                        data[field] = float(match.group(1))
                        break
                    except:
                        continue
        
        # Extract payment method
        payment_patterns = [
            r'(cash|credit|debit|visa|mastercard|amex|american express)',
            r'card[:\s]*(.*?)(?:\n|$)'
        ]
        
        for pattern in payment_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                data['payment_method'] = match.group(1).strip()[:50]
                break
        
        # Extract items (basic implementation)
        items = []
        item_pattern = r'(\d+\.?\d*)\s+(.+?)\s+\$?(\d+\.?\d*)'
        for match in re.finditer(item_pattern, text):
            try:
                items.append({
                    'quantity': float(match.group(1)),
                    'description': match.group(2).strip()[:100],
                    'price': float(match.group(3))
                })
            except:
                continue
        
        if items:
            data['items'] = json.dumps(items)
        
        return data

# Initialize database
db_manager = DatabaseManager(DATABASE_PATH)

#allowed file name check
def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Home Route
@app.route('/')
def home():
    return "Welcome to Flask!"

# Example API Endpoint
@app.route('/api', methods=['GET'])
def api():
    return jsonify({"message": "This is a sample API"})

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload receipt file endpoint"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Only PDF files are allowed'}), 400
    
    # Generate unique ID and secure filename
    file_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    file_path = os.path.join(UPLOAD_FOLDER, f"{file_id}_{filename}")
    
    try:
        file.save(file_path)
        
        # Store metadata in database
        if db_manager.insert_receipt_file(file_id, filename, file_path):
            return jsonify({
                'message': 'File uploaded successfully',
                'file_id': file_id,
                'filename': filename
            }), 201
        else:
            os.remove(file_path)  # Clean up file if database insert fails
            return jsonify({'error': 'Failed to store file metadata'}), 500
            
    except Exception as e:
        return jsonify({'error': f'Failed to upload file: {str(e)}'}), 500

@app.route('/api/validate', methods=['POST'])
def validate_file():
    """Validate uploaded PDF file"""
    data = request.get_json()
    if not data or 'file_id' not in data:
        return jsonify({'error': 'file_id is required'}), 400
    
    file_id = data['file_id']
    if not file_id:
        return jsonify({'error': 'file_id is required'}), 400
    
    file_info = db_manager.get_receipt_file(file_id)
    
    if not file_info:
        return jsonify({'error': 'File not found'}), 404
    
    # Validate PDF
    is_valid, invalid_reason = ReceiptProcessor.is_valid_pdf(file_info['file_path'])
    
    # Update database
    db_manager.update_validation_status(file_id, is_valid, invalid_reason)
    
    return jsonify({
        'file_id': file_id,
        'is_valid': is_valid,
        'invalid_reason': invalid_reason
    })

@app.route('/api/process', methods=['POST'])
def process_receipt():
    """Process receipt and extract data using OCR"""
    data = request.get_json()
    if not data or 'file_id' not in data:
        return jsonify({'error': 'file_id is required'}), 400
    
    file_id = data['file_id']
    if not file_id:
        return jsonify({'error': 'file_id is required'}), 400
    
    file_info = db_manager.get_receipt_file(file_id)
    
    if not file_info:
        return jsonify({'error': 'File not found'}), 404
    
    if not file_info['is_valid']:
        return jsonify({'error': 'File is not valid for processing'}), 400
    
    if file_info['is_processed']:
        return jsonify({'error': 'File has already been processed'}), 400
    
    try:
        # Extract text using OCR
        raw_text = ReceiptProcessor.extract_text_from_pdf(file_info['file_path'])
        
        if not raw_text:
            return jsonify({'error': 'No text could be extracted from the receipt'}), 400
        
        # Parse receipt data
        parsed_data = ReceiptProcessor.parse_receipt_data(raw_text)
        
        # Prepare receipt data for database
        receipt_data = {
            'id': str(uuid.uuid4()),
            'file_id': file_id,
            'file_path': file_info['file_path'],
            'raw_text': raw_text,
            **parsed_data
        }
        
        # Store in database
        if db_manager.insert_receipt(receipt_data):
            db_manager.update_processing_status(file_id, True)
            
            return jsonify({
                'message': 'Receipt processed successfully',
                'receipt_id': receipt_data['id'],
                'extracted_data': {k: v for k, v in parsed_data.items() if k != 'raw_text'}
            }), 201
        else:
            return jsonify({'error': 'Failed to store receipt data'}), 500
            
    except Exception as e:
        return jsonify({'error': f'Failed to process receipt: {str(e)}'}), 500
    
@app.route('/api/receipts', methods=['GET'])
def get_all_receipts():
    """Get all processed receipts"""
    try:
        receipts = db_manager.get_all_receipts()
        
        # Parse JSON fields for response
        for receipt in receipts:
            if receipt.get('items'):
                try:
                    receipt['items'] = json.loads(receipt['items'])
                except:
                    receipt['items'] = []
            
            # Remove raw_text from list response for cleaner output
            receipt.pop('raw_text', None)
        
        return jsonify({
            'receipts': receipts,
            'count': len(receipts)
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to retrieve receipts: {str(e)}'}), 500
    
@app.route('/api/receipts/<receipt_id>', methods=['GET'])
def get_receipt_by_id(receipt_id):
    """Get specific receipt by ID"""
    try:
        receipt = db_manager.get_receipt_by_id(receipt_id)
        
        if not receipt:
            return jsonify({'error': 'Receipt not found'}), 404
        
        # Parse JSON fields
        if receipt.get('items'):
            try:
                receipt['items'] = json.loads(receipt['items'])
            except:
                receipt['items'] = []
        
        return jsonify(receipt)
        
    except Exception as e:
        return jsonify({'error': f'Failed to retrieve receipt: {str(e)}'}), 500

@app.route('/api/receipts/<receipt_id>/file', methods=['GET'])
def download_receipt_file(receipt_id):
    """Download original receipt file"""
    try:
        receipt = db_manager.get_receipt_by_id(receipt_id)
        
        if not receipt:
            return jsonify({'error': 'Receipt not found'}), 404
        
        if not os.path.exists(receipt['file_path']):
            return jsonify({'error': 'Receipt file not found'}), 404
        
        return send_file(receipt['file_path'], as_attachment=True)
        
    except Exception as e:
        return jsonify({'error': f'Failed to download file: {str(e)}'}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == "__main__":
    print("Starting Receipt Management System...")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"Database: {DATABASE_PATH}")
    print("Available endpoints:")
    print("  POST /api/upload - Upload receipt file")
    print("  POST /api/validate - Validate uploaded file")
    print("  POST /api/process - Process receipt with OCR")
    print("  GET /api/receipts - List all receipts")
    print("  GET /api/receipts/{id} - Get specific receipt")
    print("  GET /api/receipts/{id}/file - Download receipt file")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
