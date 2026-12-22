import os
os.environ.setdefault("OCR_OPENCV_THREADS", "4")
from .web_server import main

if __name__ == "__main__":
    main()
