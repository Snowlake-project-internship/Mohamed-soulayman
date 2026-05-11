"""
main.py — SnowLoader Backend
=============================
uvicorn main:app --reload --port 8000

Endpoints qui matchent le frontend exactement :
  POST /api/auth/login        → AuthContext.login()
  POST /api/auth/register     → Register.handleRegister()
  POST /api/upload/analyze    → UploadCenter.handleAnalyze()
  POST /api/save              → UploadCenter.handleConfirm()
  GET  /api/import/history    → ImportHistory page
"""

import io, uuid, hashlib
import numpy as np
import pandas as pd

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
from sqlalchemy import create_engine, text
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# APP + CORS
# ──────────────────────────────────────────────

app = FastAPI(title="SnowLoader API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# DATABASE
# ──────────────────────────────────────────────

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/etl_db"
)
engine = create_engine(DATABASE_URL)

# Cache mémoire : garde les DataFrames nettoyés entre /analyze et /save
SESSION_CACHE: Dict[str, Any] = {}


def init_db():
    """Créer les tables users et import_logs au démarrage."""
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS users (
                id          SERIAL PRIMARY KEY,
                name        VARCHAR(255) NOT NULL,
                email       VARCHAR(255) UNIQUE NOT NULL,
                password    VARCHAR(255) NOT NULL,
                role        VARCHAR(50) DEFAULT 'user',
                created_at  TIMESTAMP DEFAULT NOW()
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS import_logs (
                id          SERIAL PRIMARY KEY,
                user_id     INTEGER REFERENCES users(id),
                import_ref  VARCHAR(20),
                file_name   VARCHAR(255) NOT NULL,
                org_name    VARCHAR(255),
                row_count   INTEGER DEFAULT 0,
                status      VARCHAR(50) DEFAULT 'Success',
                created_at  TIMESTAMP DEFAULT NOW()
            )
        """))
        # Insérer les users demo si absents
        for email, name, pwd, role in [
            ("admin@gmail.com", "Admin User",    "123456", "admin"),
            ("user@gmail.com",  "Sayf Eddine",   "123456", "user"),
        ]:
            result = conn.execute(
                text("SELECT id FROM users WHERE email = :e"), {"e": email}
            )
            if not result.fetchone():
                conn.execute(text("""
                    INSERT INTO users (name, email, password, role)
                    VALUES (:n, :e, :p, :r)
                """), {"n": name, "e": email, "p": _hash(pwd), "r": role})


def _hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


# ──────────────────────────────────────────────
# CLEANING — code Colab
# ──────────────────────────────────────────────

SHEETS = [
    "DM_PIC_PYL_ANALITICA_M",
    "DM_PIC_PYL_CDG_M",
    "AX_PIC_REP_CUOTA_DESC_LINEA_A",
    "AX_PIC_ANA_CDG_POS_E",
    "AX_PIC_CARGO_DESCUENTO_E",
    "DM_PIC_PYL_NIVEL2_E",
    "DM_HADES_PYL_ANALITICA_M",
    "DM_CATEGORIAS_INDICADORES",
]

CHAR_MAP = {
    "á":"a","Á":"A","é":"e","É":"E","í":"i","Í":"I",
    "ó":"o","Ó":"O","ú":"u","Ú":"U","ü":"u","Ü":"U",
    "ñ":"n","Ñ":"N","¿":"","¡":"",
    "à":"a","À":"A","â":"a","Â":"A","è":"e","È":"E",
    "ê":"e","Ê":"E","î":"i","Î":"I","ô":"o","Ô":"O",
    "ù":"u","Ù":"U","û":"u","Û":"U","ç":"c","Ç":"C",
}


def _clean_accent(val):
    if not isinstance(val, str):
        return val
    for a, n in CHAR_MAP.items():
        val = val.replace(a, n)
    return val.strip()


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )


def process_excel(file_bytes: bytes) -> Dict[str, Any]:
    # 1. Charger les sheets
    sheets: Dict[str, pd.DataFrame] = {}
    for name in SHEETS:
        try:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=name, header=0)
            sheets[name] = df.dropna(how="all")
        except Exception:
            pass

    if not sheets:
        raise ValueError("Aucune feuille reconnue dans ce fichier.")

    # 2. Nettoyer les accents
    for name, df in sheets.items():
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(_clean_accent)
        sheets[name] = df

    # 3. Détecter doublons AVANT suppression
    duplicates: Dict[str, Any] = {}
    for name, df in sheets.items():
        dupes = df[df.duplicated(keep=False)]
        if len(dupes) > 0:
            duplicates[name] = {
                "count":   len(dupes) // 2,
                "example": dupes.head(2).fillna("").to_dict("records"),
            }
        sheets[name] = df.drop_duplicates(keep="first").reset_index(drop=True)

    # 4. Corriger valeurs erreur
    for name, df in sheets.items():
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].replace(
                    {"#N/A": None, "N/A": None, "???": None,
                     "#VALUE!": None, "#REF!": None, "#DIV/0!": None}
                )
        sheets[name] = df

    # 5. Recalculer colonnes calculées
    if "DM_PIC_PYL_ANALITICA_M" in sheets:
        df = sheets["DM_PIC_PYL_ANALITICA_M"]
        df["IMPORTE_REAL"]   = _clean_numeric(df["IMPORTE_REAL"])
        df["IMPORTE_BUDGET"] = _clean_numeric(df["IMPORTE_BUDGET"])
        df["VARIACION"]      = (df["IMPORTE_REAL"] - df["IMPORTE_BUDGET"]).round(2)
        sheets["DM_PIC_PYL_ANALITICA_M"] = df

    if "DM_PIC_PYL_CDG_M" in sheets:
        df = sheets["DM_PIC_PYL_CDG_M"]
        df["IMPORTE_REAL"]        = _clean_numeric(df["IMPORTE_REAL"])
        df["IMPORTE_PRESUPUESTO"] = _clean_numeric(df["IMPORTE_PRESUPUESTO"])
        df["DESVIACION_PCT"] = np.where(
            df["IMPORTE_PRESUPUESTO"].notna() & (df["IMPORTE_PRESUPUESTO"] != 0),
            ((df["IMPORTE_REAL"] - df["IMPORTE_PRESUPUESTO"])
             / df["IMPORTE_PRESUPUESTO"] * 100).round(2),
            np.nan,
        )
        sheets["DM_PIC_PYL_CDG_M"] = df

    if "AX_PIC_REP_CUOTA_DESC_LINEA_A" in sheets:
        df = sheets["AX_PIC_REP_CUOTA_DESC_LINEA_A"]
        df["CUOTA_ASIGNADA"]   = _clean_numeric(df["CUOTA_ASIGNADA"])
        df["CUOTA_REALIZADA"]  = _clean_numeric(df["CUOTA_REALIZADA"])
        df["PCT_CUMPLIMIENTO"] = np.where(
            df["CUOTA_ASIGNADA"].notna() & (df["CUOTA_ASIGNADA"] != 0),
            (df["CUOTA_REALIZADA"] / df["CUOTA_ASIGNADA"] * 100).round(2),
            np.nan,
        )
        sheets["AX_PIC_REP_CUOTA_DESC_LINEA_A"] = df

    if "AX_PIC_ANA_CDG_POS_E" in sheets:
        df = sheets["AX_PIC_ANA_CDG_POS_E"]
        df["SALDO_INICIAL"] = _clean_numeric(df["SALDO_INICIAL"])
        df["MOVIMIENTOS"]   = _clean_numeric(df["MOVIMIENTOS"])
        df["SALDO_FINAL"]   = (df["SALDO_INICIAL"] + df["MOVIMIENTOS"]).round(2)
        sheets["AX_PIC_ANA_CDG_POS_E"] = df

    if "DM_PIC_PYL_NIVEL2_E" in sheets:
        df = sheets["DM_PIC_PYL_NIVEL2_E"]
        for c in ["INGRESOS", "COSTES_DIRECTOS", "COSTES_INDIRECTOS"]:
            df[c] = _clean_numeric(df[c])
        df["MARGEN_BRUTO"] = (df["INGRESOS"] - df["COSTES_DIRECTOS"]).round(2)
        df["EBITDA"]       = (df["MARGEN_BRUTO"] - df["COSTES_INDIRECTOS"]).round(2)
        df["MARGEN_PCT"]   = np.where(
            df["INGRESOS"].notna() & (df["INGRESOS"] != 0),
            (df["EBITDA"] / df["INGRESOS"] * 100).round(2),
            np.nan,
        )
        sheets["DM_PIC_PYL_NIVEL2_E"] = df

    if "DM_HADES_PYL_ANALITICA_M" in sheets:
        df = sheets["DM_HADES_PYL_ANALITICA_M"]
        df["MINUTOS_TOTAL"]   = pd.to_numeric(
            df["MINUTOS_TOTAL"].astype(str).str.replace(",", "").str.strip(),
            errors="coerce",
        )
        df["PRECIO_UNITARIO"] = _clean_numeric(df["PRECIO_UNITARIO"])
        df["COSTE_TOTAL"]     = (df["MINUTOS_TOTAL"] * df["PRECIO_UNITARIO"]).round(2)
        sheets["DM_HADES_PYL_ANALITICA_M"] = df

    # 6. Résumé pour le popup
    preview: Dict[str, Any] = {}
    for name, df in sheets.items():
        preview[name] = {
            "rows":    len(df),
            "columns": list(df.columns),
            "sample":  df.head(3).fillna("").to_dict("records"),
        }

    return {
        "sheets":         sheets,
        "preview":        preview,
        "duplicates":     duplicates,
        "has_duplicates": len(duplicates) > 0,
    }


# ──────────────────────────────────────────────
# DB HELPERS
# ──────────────────────────────────────────────

def _schema_exists(org: str) -> bool:
    s = org.lower().replace(" ", "_")
    with engine.connect() as conn:
        r = conn.execute(
            text("SELECT 1 FROM information_schema.schemata WHERE schema_name = :s"),
            {"s": s}
        )
        return r.fetchone() is not None


def _existing_tables(org: str) -> List[str]:
    s = org.lower().replace(" ", "_")
    with engine.connect() as conn:
        r = conn.execute(
            text("SELECT table_name FROM information_schema.tables WHERE table_schema = :s"),
            {"s": s}
        )
        return [row[0] for row in r.fetchall()]


# ──────────────────────────────────────────────
# PYDANTIC MODELS
# ──────────────────────────────────────────────

class LoginRequest(BaseModel):
    email:    str
    password: str

class RegisterRequest(BaseModel):
    name:     str
    email:    str
    password: str

class SaveRequest(BaseModel):
    session_id: str
    org_name:   str
    user_id:    Optional[int] = None


# ──────────────────────────────────────────────
# AUTH ENDPOINTS
# ──────────────────────────────────────────────

@app.post("/api/auth/login")
def login(body: LoginRequest):
    """
    Appelé par AuthContext.login()
    Retourne : { id, name, email, role }
    """
    with engine.connect() as conn:
        r = conn.execute(
            text("SELECT id, name, email, role, password FROM users WHERE email = :e"),
            {"e": body.email}
        )
        user = r.fetchone()

    if not user or user.password != _hash(body.password):
        raise HTTPException(401, "Email ou mot de passe incorrect.")

    return {
        "id":    str(user.id),
        "name":  user.name,
        "email": user.email,
        "role":  user.role,
    }


@app.post("/api/auth/register")
def register(body: RegisterRequest):
    """
    Appelé par Register.handleRegister()
    """
    with engine.connect() as conn:
        existing = conn.execute(
            text("SELECT id FROM users WHERE email = :e"), {"e": body.email}
        ).fetchone()
        if existing:
            raise HTTPException(400, "Cet email est déjà utilisé.")

    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO users (name, email, password, role) VALUES (:n, :e, :p, 'user')"),
            {"n": body.name, "e": body.email, "p": _hash(body.password)}
        )

    return {"message": "Compte créé avec succès."}


# ──────────────────────────────────────────────
# UPLOAD ENDPOINTS
# ──────────────────────────────────────────────

@app.post("/api/upload/analyze")
async def analyze(
    file:     UploadFile = File(...),
    org_name: str        = Form(...),
):
    """
    Appelé quand l'user drop un fichier Excel.
    Remplace simulateValidation() dans UploadCenter.
    """
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(400, "Seuls .xlsx et .xls sont acceptés.")

    file_bytes = await file.read()

    try:
        result = process_excel(file_bytes)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Erreur de traitement : {e}")

    org_exists      = _schema_exists(org_name)
    existing_tables = _existing_tables(org_name) if org_exists else []

    for sheet_name in result["preview"]:
        result["preview"][sheet_name]["action"] = (
            "INSERT" if sheet_name.lower() in existing_tables else "CREATE"
        )

    session_id = str(uuid.uuid4())
    SESSION_CACHE[session_id] = {
        "sheets":    result["sheets"],
        "org_name":  org_name,
        "file_name": file.filename,
    }

    return {
        "session_id":      session_id,
        "org_name":        org_name,
        "org_exists":      org_exists,
        "preview":         result["preview"],
        "duplicates":      result["duplicates"],
        "has_duplicates":  result["has_duplicates"],
        "existing_tables": existing_tables,
        "new_tables":      [s for s in result["preview"] if s.lower() not in existing_tables],
    }


@app.post("/api/save")
def save(body: SaveRequest):
    """
    Appelé quand l'user clique 'Confirmer' dans le popup.
    Remplace handleUpload() dans UploadCenter.
    """
    cached = SESSION_CACHE.get(body.session_id)
    if not cached:
        raise HTTPException(400, "Session expirée — re-uploadez le fichier.")

    sheets:    Dict[str, pd.DataFrame] = cached["sheets"]
    file_name: str                      = cached["file_name"]
    schema     = body.org_name.lower().replace(" ", "_")
    existing   = _existing_tables(body.org_name)
    created    = []
    inserted   = []
    total_rows = 0

    try:
        with engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))

            for sheet_name, df in sheets.items():
                table = sheet_name.lower()
                if table in existing:
                    df.to_sql(table, conn, schema=schema,
                              if_exists="append", index=False, method="multi")
                    inserted.append(table)
                else:
                    df.to_sql(table, conn, schema=schema,
                              if_exists="replace", index=False, method="multi")
                    created.append(table)
                total_rows += len(df)

        # Log dans import_logs
        import_ref = f"IMP-{str(uuid.uuid4())[:4].upper()}"
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO import_logs (user_id, import_ref, file_name, org_name, row_count, status)
                VALUES (:uid, :ref, :fn, :org, :rows, 'Success')
            """), {
                "uid":  body.user_id,
                "ref":  import_ref,
                "fn":   file_name,
                "org":  body.org_name,
                "rows": total_rows,
            })

    except Exception as e:
        # Log l'erreur aussi
        try:
            with engine.begin() as conn:
                conn.execute(text("""
                    INSERT INTO import_logs (user_id, file_name, org_name, row_count, status)
                    VALUES (:uid, :fn, :org, 0, 'Failed')
                """), {"uid": body.user_id, "fn": file_name, "org": body.org_name})
        except Exception:
            pass
        raise HTTPException(500, f"Erreur d'insertion : {e}")

    SESSION_CACHE.pop(body.session_id, None)

    return {
        "status":          "success",
        "message":         f"Données sauvegardées dans '{schema}'.",
        "tables_created":  created,
        "tables_inserted": inserted,
        "total_rows":      total_rows,
    }


# ──────────────────────────────────────────────
# IMPORT HISTORY
# ──────────────────────────────────────────────

@app.get("/api/import/history")
def import_history(user_id: Optional[int] = None):
    """
    Appelé par ImportHistory page.
    Retourne les vrais imports depuis import_logs.
    """
    with engine.connect() as conn:
        if user_id:
            r = conn.execute(text("""
                SELECT import_ref, file_name, created_at, row_count, status
                FROM import_logs
                WHERE user_id = :uid
                ORDER BY created_at DESC
                LIMIT 50
            """), {"uid": user_id})
        else:
            r = conn.execute(text("""
                SELECT import_ref, file_name, created_at, row_count, status
                FROM import_logs
                ORDER BY created_at DESC
                LIMIT 50
            """))
        rows = r.fetchall()

    return [
        {
            "id":       row.import_ref or f"IMP-{i+1:04d}",
            "file":     row.file_name,
            "date":     row.created_at.strftime("%b %d, %Y %H:%M") if row.created_at else "",
            "rows":     row.row_count or 0,
            "status":   row.status,
        }
        for i, row in enumerate(rows)
    ]


# ──────────────────────────────────────────────
# STARTUP
# ──────────────────────────────────────────────

@app.on_event("startup")
def startup():
    init_db()
    print("✅ Database initialized")


@app.get("/")
def root():
    return {"status": "SnowLoader API running 🚀"}
