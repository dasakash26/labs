import argparse
from src.report import build_pdf_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--roll", "-r", required=True)
    parser.add_argument("--name", "-n", required=True)
    args = parser.parse_args()

    build_pdf_report(roll_no=args.roll, student_name=args.name)
