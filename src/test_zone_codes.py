"""
test_zone_codes.py - Verify extract_zone_code() against every real
Kamloops zone code, derived directly from the filenames in docs/.

Usage:
    python3 test_zone_codes.py
"""

from query import extract_zone_code

# Every real zone code, taken directly from the actual PDF filenames
# in docs/ (Divisions 6 through 12).
REAL_ZONE_CODES = [
    "OS", "P1", "P2", "P3", "P4", "P5",                      # Division 6
    "A1", "FD", "RE", "CR1", "CR2", "CR3",                    # Division 7
    "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8",           # Division 8
    "RM1", "RM2", "RM3", "RM4", "RM5", "MHP", "MHS",          # Division 9
    "CBD", "CNS", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8",  # Division 10
    "I1", "I1S", "I2", "I3", "T1",                            # Division 11
    "CD1", "CD2", "CD3", "CD4", "CD5", "CD6", "CD7", "CD8", "CD9", "CD10",  # Division 12
]

def main():
    passed, failed = [], []
    for code in REAL_ZONE_CODES:
        question = f"what can I build in the {code} zone"
        result = extract_zone_code(question)
        if result and result.upper() == code.upper():
            passed.append(code)
        else:
            failed.append((code, result))

    print(f"Passed: {len(passed)}/{len(REAL_ZONE_CODES)}")
    if failed:
        print(f"\nFailed ({len(failed)}):")
        for code, got in failed:
            print(f"  {code!r} -> extracted {got!r}")
    else:
        print("All zone codes matched correctly.")

if __name__ == "__main__":
    main()