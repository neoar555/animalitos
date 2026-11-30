"""
Animalitos GO - Backend (FastAPI + Supabase)

Un solo archivo con:
  - Registro y login (contrasenas con HASH bcrypt)
  - JWT firmado (HS256) con el rol dentro del token
  - Capturas con foto (se sube a Supabase Storage desde AQUI, no desde la app)
  - Feed publico (solo capturas aprobadas), "me gusta"
  - Endpoints de administrador (aprobar con rareza / rechazar)

La base de datos es Supabase (Postgres en la nube). Hablamos con ella por su
API REST (HTTPS) usando la clave SECRETA, que vive solo en variables de entorno.
"""
import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

import bcrypt
import httpx
import jwt
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

try:  # en local lee el archivo .env; en Render las variables ya vienen puestas
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

log = logging.getLogger("animalitos")
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Configuracion (todo viene de variables de entorno, nada de secretos en codigo)
# ---------------------------------------------------------------------------


def _clean_url(url: Optional[str]) -> str:
    url = (url or "").strip().rstrip("/")
    if url.endswith("/rest/v1"):  # por si pegan la URL de la API completa
        url = url[: -len("/rest/v1")]
    return url


SUPABASE_URL = _clean_url(os.getenv("SUPABASE_URL"))
SUPABASE_KEY = (os.getenv("SUPABASE_SECRET_KEY") or "").strip()
JWT_SECRET = os.getenv("JWT_SECRET", "")
TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "1440"))  # 24 h por defecto
BUCKET = "captures"
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("Faltan SUPABASE_URL y/o SUPABASE_SECRET_KEY en las variables de entorno.")
if SUPABASE_KEY.startswith("sb_publishable_"):
    raise RuntimeError(
        "SUPABASE_SECRET_KEY tiene la clave PUBLICA (sb_publishable_...). "
        "El backend necesita la clave SECRETA (sb_secret_...) de Project Settings > API Keys."
    )
if len(JWT_SECRET) < 32:
    raise RuntimeError("JWT_SECRET debe tener al menos 32 caracteres.")

AnimalType = Literal["mamifero", "ave", "reptil", "anfibio", "pez", "insecto", "otro"]
Rarity = Literal["comun", "poco_comun", "rara", "epica", "legendaria"]
Status = Literal["pending", "approved", "rejected"]

# ---------------------------------------------------------------------------
# Contrasenas: HASH con bcrypt (nunca se guarda el texto plano)
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:  # contrasena de mas de 72 bytes o hash invalido
        return False


# Hash de relleno: se compara contra el cuando el correo no existe, para que
# login tarde parecido exista o no el usuario (evita adivinar correos por tiempo).
DUMMY_HASH = hash_password(uuid.uuid4().hex)

# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------


def create_token(user: dict) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["id"],  # quien es
        "role": user["role"],  # 'user' o 'admin'
        "username": user["username"],
        "iat": now,
        "exp": now + timedelta(minutes=TOKEN_MINUTES),  # caduca
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict:
    """Valida el header 'Authorization: Bearer <token>' en cada peticion protegida."""
    if creds is None:
        raise HTTPException(401, "Falta el token", headers={"WWW-Authenticate": "Bearer"})
    try:
        payload = jwt.decode(
            creds.credentials,
            JWT_SECRET,
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "El token expiro, vuelve a iniciar sesion")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Token invalido")
    return {
        "id": payload["sub"],
        "role": payload.get("role", "user"),
        "username": payload.get("username"),
    }


async def require_admin(user: dict = Depends(get_current_user)) -> dict:
    """Solo admins. Ademas del claim del token, confirma el rol en la base."""
    if user["role"] != "admin":
        raise HTTPException(403, "Solo administradores")
    rows = await db("GET", "users", params={"id": f"eq.{user['id']}", "select": "role"})
    if not rows or rows[0]["role"] != "admin":
        raise HTTPException(403, "Solo administradores")
    return user


# ---------------------------------------------------------------------------
# Limite de intentos de login (en memoria; suficiente para este proyecto)
# ---------------------------------------------------------------------------
MAX_FAILS = 5
FAIL_WINDOW = 300  # segundos
_fails: dict = {}


def _check_lock(key: str) -> None:
    rec = _fails.get(key)
    if rec and time.time() - rec[1] < FAIL_WINDOW and rec[0] >= MAX_FAILS:
        raise HTTPException(429, "Demasiados intentos. Espera unos minutos.")


def _register_fail(key: str) -> None:
    now = time.time()
    rec = _fails.get(key)
    if not rec or now - rec[1] >= FAIL_WINDOW:
        _fails[key] = (1, now)
    else:
        _fails[key] = (rec[0] + 1, rec[1])


# ---------------------------------------------------------------------------
# Acceso a Supabase (REST + Storage) por HTTPS
# ---------------------------------------------------------------------------
_http: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _http
    _http = httpx.AsyncClient(timeout=20.0)
    yield
    await _http.aclose()


class DuplicateError(Exception):
    """Violacion de UNIQUE en la base (correo/usuario repetido, like repetido...)."""


def _sb_headers(extra: Optional[dict] = None) -> dict:
    headers = {"apikey": SUPABASE_KEY}
    if SUPABASE_KEY.startswith("eyJ"):  # clave antigua tipo JWT (service_role)
        headers["Authorization"] = f"Bearer {SUPABASE_KEY}"
    if extra:
        headers.update(extra)
    return headers


async def db(method: str, table: str, *, params: Optional[dict] = None, body=None) -> list:
    headers = _sb_headers({"Prefer": "return=representation"})
    try:
        r = await _http.request(
            method, f"{SUPABASE_URL}/rest/v1/{table}", params=params, json=body, headers=headers
        )
    except httpx.HTTPError as e:
        log.error("No se pudo conectar con Supabase: %s", e)
        raise HTTPException(502, "No se pudo conectar con la base de datos")
    if r.status_code == 409:
        raise DuplicateError()
    if r.status_code >= 400:
        log.error("Supabase %s %s -> %s %s", method, table, r.status_code, r.text[:300])
        raise HTTPException(502, "Error en la base de datos")
    return r.json() if r.content else []


async def upload_image(path: str, data: bytes, mime: str) -> str:
    """Sube la foto a Supabase Storage y devuelve su URL publica."""
    try:
        r = await _http.post(
            f"{SUPABASE_URL}/storage/v1/object/{BUCKET}/{path}",
            content=data,
            headers=_sb_headers({"Content-Type": mime, "x-upsert": "false"}),
        )
    except httpx.HTTPError as e:
        log.error("Fallo subiendo imagen: %s", e)
        raise HTTPException(502, "No se pudo guardar la imagen")
    if r.status_code >= 400:
        log.error("Storage upload -> %s %s", r.status_code, r.text[:300])
        raise HTTPException(502, "No se pudo guardar la imagen")
    return f"{SUPABASE_URL}/storage/v1/object/public/{BUCKET}/{path}"


async def delete_image(path: str) -> None:
    try:
        await _http.delete(
            f"{SUPABASE_URL}/storage/v1/object/{BUCKET}/{path}", headers=_sb_headers()
        )
    except httpx.HTTPError:
        log.warning("No se pudo borrar la imagen huerfana %s", path)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def sniff_image(data: bytes) -> Optional[tuple]:
    """Detecta el tipo REAL de imagen por sus primeros bytes (no confiamos en el cliente)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", "image/webp"
    return None


def approx(value: Optional[float]) -> Optional[float]:
    """Ubicacion aproximada: 2 decimales ~ 1 km. Nunca se guarda la posicion exacta."""
    return None if value is None else round(value, 2)


# Campos de una captura + dueno + conteo de "me gusta" (un solo request a la base)
CAPTURE_SELECT = (
    "id,nickname,animal_name,animal_type,species,rarity,image_url,lat,lng,"
    "status,rejection_reason,created_at,owner:users!user_id(username),reactions(count)"
)


def shape(row: dict, liked: set) -> dict:
    owner = row.get("owner") or {}
    counts = row.get("reactions") or []
    return {
        "id": row["id"],
        "nickname": row["nickname"],
        "animal_name": row["animal_name"],
        "animal_type": row["animal_type"],
        "species": row.get("species"),
        "rarity": row.get("rarity"),
        "image_url": row["image_url"],
        "lat": row.get("lat"),
        "lng": row.get("lng"),
        "status": row["status"],
        "rejection_reason": row.get("rejection_reason"),
        "created_at": row["created_at"],
        "owner_username": owner.get("username"),
        "likes_count": counts[0].get("count", 0) if counts else 0,
        "liked_by_me": row["id"] in liked,
    }


async def liked_ids(user_id: str, ids: list) -> set:
    if not ids:
        return set()
    rows = await db(
        "GET",
        "reactions",
        params={
            "user_id": f"eq.{user_id}",
            "capture_id": "in.(" + ",".join(ids) + ")",
            "select": "capture_id",
        },
    )
    return {r["capture_id"] for r in rows}


async def list_captures(user_id: str, params: dict) -> list:
    rows = await db("GET", "captures", params={"select": CAPTURE_SELECT, **params})
    liked = await liked_ids(user_id, [r["id"] for r in rows])
    return [shape(r, liked) for r in rows]


# ---------------------------------------------------------------------------
# Modelos de entrada
# ---------------------------------------------------------------------------


class RegisterIn(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_]{3,20}$")
    email: str = Field(max_length=120, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=72)

    @field_validator("password")
    @classmethod
    def _max_72_bytes(cls, v: str) -> str:
        if len(v.encode("utf-8")) > 72:
            raise ValueError("La contrasena es demasiado larga (maximo 72 bytes)")
        return v


class LoginIn(BaseModel):
    email: str = Field(max_length=120)
    password: str = Field(max_length=72)


class ApproveIn(BaseModel):
    rarity: Rarity


class RejectIn(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=200)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Animalitos GO API", version="1.0.0", lifespan=lifespan)


@app.get("/")
async def root():
    return {"name": "Animalitos GO API", "docs": "/docs"}


@app.get("/health")
async def health():
    return {"status": "ok"}


# ----- Autenticacion -------------------------------------------------------


def auth_response(user: dict) -> dict:
    return {
        "access_token": create_token(user),
        "token_type": "bearer",
        "expires_in": TOKEN_MINUTES * 60,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"],
        },
    }


@app.post("/auth/register", status_code=201)
async def register(data: RegisterIn):
    pw_hash = await asyncio.to_thread(hash_password, data.password)
    try:
        # El rol NO viene del cliente: la base lo pone en 'user' por defecto.
        rows = await db(
            "POST",
            "users",
            body={
                "username": data.username,
                "email": data.email.strip().lower(),
                "password_hash": pw_hash,
            },
        )
    except DuplicateError:
        raise HTTPException(409, "Ese correo o nombre de usuario ya esta registrado")
    return auth_response(rows[0])


@app.post("/auth/login")
async def login(data: LoginIn):
    email = data.email.strip().lower()
    _check_lock(email)
    rows = await db(
        "GET",
        "users",
        params={
            "email": f"eq.{email}",
            "select": "id,username,email,role,password_hash",
            "limit": "1",
        },
    )
    user = rows[0] if rows else None
    ok = await asyncio.to_thread(
        verify_password, data.password, user["password_hash"] if user else DUMMY_HASH
    )
    if not user or not ok:
        _register_fail(email)
        raise HTTPException(401, "Correo o contrasena incorrectos")
    _fails.pop(email, None)
    return auth_response(user)


@app.get("/auth/me")
async def me(current: dict = Depends(get_current_user)):
    rows = await db(
        "GET",
        "users",
        params={"id": f"eq.{current['id']}", "select": "id,username,email,role,created_at"},
    )
    if not rows:
        raise HTTPException(401, "El usuario ya no existe")
    return rows[0]


# ----- Capturas (usuarios) ---------------------------------------------------


@app.post("/captures", status_code=201)
async def create_capture(
    nickname: str = Form(..., max_length=40),
    animal_name: str = Form(..., max_length=40),
    animal_type: AnimalType = Form(...),
    species: Optional[str] = Form(None, max_length=60),
    lat: Optional[float] = Form(None, ge=-90, le=90),
    lng: Optional[float] = Form(None, ge=-180, le=180),
    image: UploadFile = File(...),
    current: dict = Depends(get_current_user),
):
    nickname, animal_name = nickname.strip(), animal_name.strip()
    species = (species or "").strip() or None
    if not nickname or not animal_name:
        raise HTTPException(422, "El apodo y el nombre del animal son obligatorios")
    if (lat is None) != (lng is None):
        raise HTTPException(422, "Manda lat y lng juntos, o ninguno")

    data = await image.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "La imagen pesa mas de 5 MB")
    kind = sniff_image(data)
    if kind is None:
        raise HTTPException(415, "Solo se aceptan imagenes JPG, PNG o WEBP")
    ext, mime = kind

    path = f"{current['id']}/{uuid.uuid4().hex}.{ext}"
    image_url = await upload_image(path, data, mime)
    try:
        rows = await db(
            "POST",
            "captures",
            body={
                "user_id": current["id"],
                "nickname": nickname,
                "animal_name": animal_name,
                "animal_type": animal_type,
                "species": species,
                "image_url": image_url,
                "image_path": path,
                "lat": approx(lat),
                "lng": approx(lng),
            },
        )
    except Exception:
        await delete_image(path)  # no dejar fotos huerfanas en el bucket
        raise
    return {"id": rows[0]["id"], "status": rows[0]["status"], "image_url": image_url}


@app.get("/captures/feed")
async def feed(
    limit: int = Query(20, ge=1, le=50),
    offset: int = Query(0, ge=0),
    current: dict = Depends(get_current_user),
):
    """Feed publico: solo capturas aprobadas, las mas nuevas primero."""
    return await list_captures(
        current["id"],
        {
            "status": "eq.approved",
            "order": "created_at.desc",
            "limit": str(limit),
            "offset": str(offset),
        },
    )


@app.get("/captures/mine")
async def my_captures(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current: dict = Depends(get_current_user),
):
    """Mi coleccion, con el estado de cada una (pendiente / aprobada / rechazada)."""
    return await list_captures(
        current["id"],
        {
            "user_id": f"eq.{current['id']}",
            "order": "created_at.desc",
            "limit": str(limit),
            "offset": str(offset),
        },
    )


async def likes_count(capture_id: str) -> int:
    rows = await db(
        "GET", "captures", params={"id": f"eq.{capture_id}", "select": "reactions(count)"}
    )
    if not rows or not rows[0].get("reactions"):
        return 0
    return rows[0]["reactions"][0].get("count", 0)


@app.post("/captures/{capture_id}/like")
async def like(capture_id: uuid.UUID, current: dict = Depends(get_current_user)):
    cid = str(capture_id)
    found = await db(
        "GET", "captures", params={"id": f"eq.{cid}", "status": "eq.approved", "select": "id"}
    )
    if not found:
        raise HTTPException(404, "Captura no encontrada")
    try:
        await db("POST", "reactions", body={"capture_id": cid, "user_id": current["id"]})
    except DuplicateError:
        pass  # ya le habias dado like: no pasa nada (idempotente)
    return {"liked": True, "likes_count": await likes_count(cid)}


@app.delete("/captures/{capture_id}/like")
async def unlike(capture_id: uuid.UUID, current: dict = Depends(get_current_user)):
    cid = str(capture_id)
    await db(
        "DELETE", "reactions", params={"capture_id": f"eq.{cid}", "user_id": f"eq.{current['id']}"}
    )
    return {"liked": False, "likes_count": await likes_count(cid)}


# ----- Administrador -------------------------------------------------------


@app.get("/admin/captures")
async def admin_list(
    status: Status = "pending",
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    admin: dict = Depends(require_admin),
):
    return await list_captures(
        admin["id"],
        {
            "status": f"eq.{status}",
            "order": "created_at.asc" if status == "pending" else "created_at.desc",
            "limit": str(limit),
            "offset": str(offset),
        },
    )


async def _review(capture_id: uuid.UUID, admin: dict, changes: dict) -> dict:
    changes = {
        **changes,
        "reviewed_by": admin["id"],
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    rows = await db("PATCH", "captures", params={"id": f"eq.{capture_id}"}, body=changes)
    if not rows:
        raise HTTPException(404, "Captura no encontrada")
    return {"id": rows[0]["id"], "status": rows[0]["status"], "rarity": rows[0]["rarity"]}


@app.post("/admin/captures/{capture_id}/approve")
async def approve(capture_id: uuid.UUID, data: ApproveIn, admin: dict = Depends(require_admin)):
    return await _review(
        capture_id,
        admin,
        {"status": "approved", "rarity": data.rarity, "rejection_reason": None},
    )


@app.post("/admin/captures/{capture_id}/reject")
async def reject(capture_id: uuid.UUID, data: RejectIn, admin: dict = Depends(require_admin)):
    reason = (data.reason or "").strip() or None
    return await _review(
        capture_id,
        admin,
        {"status": "rejected", "rarity": None, "rejection_reason": reason},
    )
