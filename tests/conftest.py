import os

# Synthetic test releases carry no CTD report headers, so allow them in tests only.
os.environ.setdefault("DTD_ALLOW_UNDATED", "1")
