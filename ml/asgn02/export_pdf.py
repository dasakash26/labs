#!/usr/bin/env python3
"""
Converts the finalized DOCX report into a submission PDF using Microsoft Word via AppleScript.
"""
import sys
import subprocess
from pathlib import Path

def convert_docx_to_pdf(docx_path, pdf_path):
    docx_file = Path(docx_path).resolve()
    pdf_file = Path(pdf_path).resolve()
    
    if not docx_file.exists():
        raise FileNotFoundError(f"DOCX file '{docx_file}' not found.")
        
    script = f'''
    tell application "Microsoft Word"
        activate
        set doc to open POSIX file "{docx_file}"
        save as doc file format format PDF file name "{pdf_file}"
        close doc saving no
    end tell
    '''
    
    print(f"Converting '{docx_file.name}' -> '{pdf_file.name}' via Microsoft Word...")
    result = subprocess.run(['osascript', '-e', script], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"AppleScript error: {result.stderr}")
        print("Note: If Word prompts for permissions, grant Automation access in System Settings -> Privacy & Security -> Automation.")
    else:
        print(f"SUCCESS: Created submission PDF -> {pdf_file}")

if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else '002311001087_Akash_Das_Assignment_2.docx'
    dst = sys.argv[2] if len(sys.argv) > 2 else '002311001087_Akash_Das.pdf'
    convert_docx_to_pdf(src, dst)
