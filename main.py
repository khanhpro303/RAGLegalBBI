import os

import uvicorn
from dotenv import load_dotenv

from services.Auth import auth_disabled

load_dotenv()

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    # Tắt đăng nhập thì chỉ mở trên chính máy này, tránh vô tình để cả mạng dùng tự do
    host = os.getenv("HOST") or ("127.0.0.1" if auth_disabled() else "0.0.0.0")
    print(f"Starting server on http://{host}:{port}")
    uvicorn.run("api.app:app", host=host, port=port, reload=False)
