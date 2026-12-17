# -*- coding: utf-8 -*-
"""DB 접속 공용 (quant/.env). KRX 요청 없음."""
import os, urllib.parse
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
QUANT = Path(__file__).resolve().parents[3] / "quant"
load_dotenv(QUANT / ".env")
_eng = create_engine(f"mysql+pymysql://{os.getenv('DB_USER')}:{urllib.parse.quote_plus(os.getenv('DB_PASSWORD'))}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}")
def q(sql):
    with _eng.connect() as c:
        return pd.read_sql(text(sql), c)
