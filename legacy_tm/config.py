# TM config - Jarvis Bank FIU
# last touched by D.K. before transfer to Payments team

REPORTING_THRESHOLD = 10000      # CAD
STRUCTURING_FLOOR = 8000         # deposits at/above this count toward structuring
STRUCTURING_MIN_TXNS = 2
FANIN_MIN = 8                    # senders into one acct in 24h
FANOUT_MIN = 8
PASSTHRU_RATIO = 0.9
PASSTHRU_HOURS = 48

INPUT_FILE = "C:/Users/dkhan/Desktop/HI-Small_Trans.csv"
OUTPUT_FILE = "alerts.csv"
