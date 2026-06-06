"""
Synthetic dataset generator for Indonesian financial transaction messages.

Each example is a (message, gold_record) pair. Because we generate both the
surface text and its structured truth together, the labels are always exact —
the dataset is large, clean, and free, and the *variation* (issuers, layouts,
number formats, optional fields, abbreviations, typos) is what forces the model
to generalise rather than memorise one template.

Issuers cover the Indonesian market: BCA, Mandiri, BNI, BRI banks; GoPay, OVO,
DANA, ShopeePay, LinkAja e-wallets; plus QRIS and ATM flows.
"""
from __future__ import annotations

import random

# ── Vocabularies ─────────────────────────────────────────────────────────────
BANKS = ["BCA", "Mandiri", "BNI", "BRI", "CIMB", "Permata", "BTN"]
WALLETS = ["GoPay", "OVO", "DANA", "ShopeePay", "LinkAja"]

FIRST = ["Budi", "Siti", "Agus", "Dewi", "Andi", "Rina", "Eko", "Putri", "Joko",
         "Wati", "Hadi", "Sri", "Bayu", "Ayu", "Dimas", "Lina", "Fajar", "Maya",
         "Rizki", "Nur", "Yusuf", "Indah", "Arif", "Tika", "Doni", "Sari"]
LAST = ["Santoso", "Wijaya", "Pratama", "Lestari", "Nugroho", "Saputra",
        "Hidayat", "Kusuma", "Halim", "Permana", "Susanto", "Rahmawati",
        "Gunawan", "Maulana", "Anggraini", "Setiawan"]

MERCHANTS = ["Tokopedia", "Shopee", "Indomaret", "Alfamart", "Lazada", "Blibli",
             "Gojek", "Grab", "Starbucks", "KFC", "McDonalds", "Warung Kopi Senja",
             "Toko Berkah Jaya", "Apotek Sehat", "Bukalapak", "Tiket.com"]
BILLERS = ["PLN", "PDAM", "BPJS Kesehatan", "Telkom IndiHome", "Telkomsel",
           "XL Axiata", "Indosat", "BPJS Ketenagakerjaan", "First Media"]
PROVIDERS = ["Telkomsel", "XL", "Indosat", "Tri", "Smartfren", "by.U"]


# ── Random value helpers ─────────────────────────────────────────────────────

def rand_amount() -> int:
    """A plausible Rupiah amount, biased to round-ish values."""
    style = random.random()
    if style < 0.4:
        return random.randint(1, 50) * 10_000          # 10k–500k
    if style < 0.7:
        return random.randint(1, 30) * 50_000          # up to 1.5M
    if style < 0.9:
        return random.randint(1, 20) * 100_000         # up to 2M
    return random.randint(10, 999) * 5_000             # odd-ish


def rand_name() -> str:
    if random.random() < 0.5:
        return f"{random.choice(FIRST)} {random.choice(LAST)}"
    return random.choice(FIRST)


def rand_phone() -> str:
    return "08" + "".join(random.choice("0123456789") for _ in range(random.choice([9, 10])))


def rand_datetime() -> str:
    d, m = random.randint(1, 28), random.randint(1, 12)
    fmt = random.random()
    date = (f"{d:02d}/{m:02d}" if fmt < 0.4 else
            f"{d:02d}/{m:02d}/{random.randint(23, 25)}" if fmt < 0.7 else
            f"{d:02d}-{m:02d}-20{random.randint(23, 25)}")
    if random.random() < 0.6:
        date += f" {random.randint(0,23):02d}:{random.randint(0,59):02d}"
    return date


def rand_ref() -> str:
    style = random.random()
    if style < 0.5:
        return "".join(random.choice("0123456789") for _ in range(random.choice([6, 8, 10])))
    return "".join(random.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
                   for _ in range(random.choice([8, 10, 12])))


def fmt_money(amount: int) -> str:
    """Render an integer amount in one of several Indonesian styles."""
    style = random.random()
    grouped = f"{amount:,}".replace(",", ".")          # 1.500.000
    prefix = random.choice(["Rp", "Rp ", "IDR ", ""])
    if style < 0.55:
        return f"{prefix}{grouped}"
    if style < 0.8:
        return f"{prefix}{amount}"                      # Rp1500000
    # abbreviated rb/jt for clean multiples
    if amount % 1_000_000 == 0:
        return f"{prefix}{amount // 1_000_000}jt"
    if amount % 100_000 == 0 and amount >= 1_000_000:
        return f"{prefix}{amount/1_000_000:.1f}".replace(".", ",") + "jt"
    if amount % 1000 == 0:
        return f"{prefix}{amount // 1000}rb"
    return f"{prefix}{grouped}"


def _maybe(value, p=0.8):
    """Include a value with probability p, else None (field absent)."""
    return value if random.random() < p else None


def _typo(text: str) -> str:
    """Occasionally inject a realistic SMS-style typo / casing shift."""
    if random.random() < 0.12:
        text = text.replace("berhasil", random.choice(["berhsil", "BERHASIL", "sukses"]))
    if random.random() < 0.08:
        text = text.lower()
    return text


# ── Per-type message builders → (message, gold_record) ──────────────────────

def _record(bank, type_, amount, counterparty, dt, balance, ref) -> dict:
    return {"bank": bank, "type": type_, "amount": amount,
            "counterparty": counterparty, "datetime": dt,
            "balance": balance, "ref": ref}


def gen_transfer():
    bank = random.choice(BANKS)
    amt = rand_amount(); who = rand_name()
    dt = _maybe(rand_datetime()); bal = _maybe(rand_amount(), 0.7); ref = _maybe(rand_ref(), 0.6)
    parts = [f"{bank}", random.choice(["Transfer", "TRANSFER", "Trf"]),
             fmt_money(amt), f"ke {who}"]
    if dt:
        parts.insert(1, dt)
    body = " ".join(parts)
    if ref:
        body += f" Ref {ref}"
    if bal:
        body += f" {random.choice(['Saldo', 'Sisa', 'Sisa saldo'])} {fmt_money(bal)}"
    return _typo(body), _record(bank, "transfer", amt, who, dt, bal, ref)


def gen_payment():
    bank = random.choice(BANKS + WALLETS)
    amt = rand_amount(); biller = random.choice(BILLERS)
    dt = _maybe(rand_datetime(), 0.7); bal = _maybe(rand_amount(), 0.7); ref = _maybe(rand_ref(), 0.5)
    body = f"{bank}: {random.choice(['Pembayaran', 'Bayar', 'Pmbyran'])} {fmt_money(amt)} ke {biller} {random.choice(['berhasil', 'sukses', ''])}".strip()
    if dt:
        body += f" {dt}"
    if ref:
        body += f" Ref {ref}"
    if bal:
        body += f" Saldo {fmt_money(bal)}"
    return _typo(body), _record(bank, "payment", amt, biller, dt, bal, ref)


def gen_purchase():
    issuer = random.choice(WALLETS + BANKS)
    amt = rand_amount(); merch = random.choice(MERCHANTS)
    dt = _maybe(rand_datetime(), 0.6); bal = _maybe(rand_amount(), 0.75); ref = _maybe(rand_ref(), 0.5)
    body = f"{issuer}: Pembayaran {fmt_money(amt)} di {merch} {random.choice(['berhasil', 'sukses'])}"
    if dt:
        body += f" {dt}"
    if bal:
        body += f". Saldo {issuer} {fmt_money(bal)}"
    if ref:
        body += f" ID {ref}"
    return _typo(body), _record(issuer, "purchase", amt, merch, dt, bal, ref)


def gen_topup():
    wallet = random.choice(WALLETS)
    amt = rand_amount()
    is_pulsa = random.random() < 0.5
    cp = random.choice(PROVIDERS) if is_pulsa else None
    dt = _maybe(rand_datetime(), 0.5); bal = _maybe(rand_amount(), 0.8); ref = _maybe(rand_ref(), 0.5)
    what = f"Pulsa {cp}" if cp else f"saldo {wallet}"
    body = f"{wallet}: Top up {what} {fmt_money(amt)} {random.choice(['berhasil', 'sukses'])}"
    if dt:
        body += f" {dt}"
    if bal:
        body += f". Saldo {fmt_money(bal)}"
    if ref:
        body += f" Ref {ref}"
    return _typo(body), _record(wallet, "topup", amt, cp, dt, bal, ref)


def gen_withdrawal():
    bank = random.choice(BANKS)
    amt = random.choice([50_000, 100_000, 200_000, 300_000, 500_000, 1_000_000, 1_500_000])
    dt = _maybe(rand_datetime(), 0.7); bal = _maybe(rand_amount(), 0.8); ref = _maybe(rand_ref(), 0.5)
    body = f"{bank}: {random.choice(['Tarik tunai', 'Penarikan', 'TARIK TUNAI'])} {fmt_money(amt)}"
    if dt:
        body += f" {dt}"
    body += f" ATM {random.randint(1000, 9999)}"
    if bal:
        body += f" Saldo {fmt_money(bal)}"
    if ref:
        body += f" Ref {ref}"
    return _typo(body), _record(bank, "withdrawal", amt, None, dt, bal, ref)


def gen_qris():
    issuer = random.choice(WALLETS + BANKS)
    amt = rand_amount(); merch = random.choice(MERCHANTS)
    dt = _maybe(rand_datetime(), 0.55); bal = _maybe(rand_amount(), 0.7); ref = _maybe(rand_ref(), 0.6)
    body = f"QRIS {issuer}: Bayar {fmt_money(amt)} ke {merch} {random.choice(['berhasil', 'sukses'])}"
    if dt:
        body += f" {dt}"
    if ref:
        body += f" Ref QR{ref}"
    if bal:
        body += f" Saldo {fmt_money(bal)}"
    rec = _record(issuer, "qris", amt, merch, dt, bal, (f"QR{ref}" if ref else None))
    return _typo(body), rec


def gen_admin_fee():
    bank = random.choice(BANKS)
    amt = random.choice([2500, 5000, 6500, 7500, 10_000, 15_000])
    dt = _maybe(rand_datetime(), 0.6); bal = _maybe(rand_amount(), 0.8)
    body = f"{bank}: {random.choice(['Biaya admin', 'Biaya administrasi', 'Adm'])} {fmt_money(amt)}"
    if dt:
        body += f" {dt}"
    if bal:
        body += f" Saldo {fmt_money(bal)}"
    return _typo(body), _record(bank, "admin_fee", amt, None, dt, bal, None)


def gen_refund():
    issuer = random.choice(WALLETS)
    amt = rand_amount(); merch = random.choice(MERCHANTS)
    dt = _maybe(rand_datetime(), 0.5); bal = _maybe(rand_amount(), 0.75); ref = _maybe(rand_ref(), 0.6)
    body = f"{issuer}: Refund {fmt_money(amt)} dari {merch} {random.choice(['berhasil', 'diterima'])}"
    if dt:
        body += f" {dt}"
    if bal:
        body += f". Saldo {fmt_money(bal)}"
    if ref:
        body += f" Ref {ref}"
    return _typo(body), _record(issuer, "refund", amt, merch, dt, bal, ref)


_GENERATORS = [
    (gen_transfer, 0.22), (gen_payment, 0.16), (gen_purchase, 0.18),
    (gen_topup, 0.12), (gen_withdrawal, 0.10), (gen_qris, 0.12),
    (gen_admin_fee, 0.05), (gen_refund, 0.05),
]


def generate_one():
    r = random.random()
    cum = 0.0
    for gen, w in _GENERATORS:
        cum += w
        if r <= cum:
            return gen()
    return _GENERATORS[0][0]()


def generate_dataset(n: int, seed: int):
    """Generate n unique (message, record) pairs."""
    random.seed(seed)
    seen, rows = set(), []
    attempts = 0
    while len(rows) < n and attempts < n * 5:
        attempts += 1
        msg, rec = generate_one()
        if msg in seen:
            continue
        seen.add(msg)
        rows.append({"message": msg, "record": rec})
    return rows
