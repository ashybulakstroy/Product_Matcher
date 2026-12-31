import os
os.environ.setdefault("OCR_OPENCV_THREADS", "4")
from .web_server import main

if __name__ == "__main__":
    from .config import setting
    if setting("HYBRID_AUTO_DOWNLOAD", "1") == "1":
        from .hybrid_setup import prepare
        prepare()
    main()
