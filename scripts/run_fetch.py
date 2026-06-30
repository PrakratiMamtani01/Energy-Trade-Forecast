"""Stage 1 entry point - pull the ENTSO-E dataset.

Logic lives in data_fetch.py (runner) and client.py (API definitions).
"""
from data_fetch import main

if __name__ == "__main__":
    main()