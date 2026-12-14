"""Clean the UCI workbook and write transaction and invoice-event tables."""

from retail_churn.data.prepare import prepare_interim

if __name__ == "__main__":
    for key, value in prepare_interim().items():
        print(f"{key}: {value}")

