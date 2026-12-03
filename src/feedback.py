import json
from pathlib import Path
from typing import Optional

from src.analyzer import SessionSummary

DEFAULT_LOG_PATH = Path("data/sessions.json")


def load_sessions(log_path: Path = DEFAULT_LOG_PATH) -> list[dict]:
    if not log_path.exists():
        return []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_session(summary: SessionSummary, log_path: Path = DEFAULT_LOG_PATH) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(log_path)
    record = summary.to_dict()
    sessions.append(record)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(sessions, f, indent=2, ensure_ascii=False)
    return record


def get_last_session(log_path: Path = DEFAULT_LOG_PATH) -> Optional[dict]:
    sessions = load_sessions(log_path)
    return sessions[-1] if sessions else None


def generate_feedback(
    summary: SessionSummary,
    previous_session: Optional[dict] = None,
) -> list[dict]:
    """Menghasilkan minimal 3 saran konkret berbasis threshold (100% lokal)."""
    items: list[dict] = []

    # 1. Evaluasi Pacing (WPM)
    wpm = round(summary.wpm, 1)
    if summary.total_words == 0:
        items.append({
            "category": "Pacing (WPM)",
            "level": "warning",
            "message": "Belum ada ucapan yang tertangkap. Pastikan mikrofon aktif dan coba bicara lebih jelas.",
        })
    elif wpm < 120:
        items.append({
            "category": "Pacing (WPM)",
            "level": "warning",
            "message": (
                f"Kecepatan bicaramu {wpm} WPM (terlalu lambat; target ideal IELTS/interview 120–150 WPM). "
                "Coba kurangi jeda antar-frasa dan latih transisi kalimat agar terdengar lebih percaya diri."
            ),
        })
    elif wpm <= 150:
        items.append({
            "category": "Pacing (WPM)",
            "level": "good",
            "message": (
                f"Kecepatan bicaramu {wpm} WPM sudah masuk zona ideal (120–150 WPM). "
                "Pertahankan tempo ini agar artikulasi tetap jelas dan mudah diikuti penguji."
            ),
        })
    else:
        items.append({
            "category": "Pacing (WPM)",
            "level": "warning",
            "message": (
                f"Kecepatan bicaramu {wpm} WPM (terlalu cepat; target ideal 120–150 WPM). "
                "Beri jeda singkat 0,5 detik di akhir kalimat supaya intonasi lebih terkontrol dan tidak terburu-buru."
            ),
        })

    # 2. Evaluasi Lexical Fillers
    if summary.total_fillers == 0:
        items.append({
            "category": "Lexical Fillers",
            "level": "good",
            "message": "Tidak terdeteksi lexical fillers (actually, basically, literally, dll.). Pilihan diksimu sudah bersih.",
        })
    else:
        sorted_fillers = sorted(
            summary.filler_counts.items(), key=lambda x: x[1], reverse=True
        )
        top_str = ", ".join(f"'{k}' ({v}x)" for k, v in sorted_fillers[:3])
        if summary.fillers_per_min > 2.0 or summary.total_fillers >= 4:
            items.append({
                "category": "Lexical Fillers",
                "level": "alert",
                "message": (
                    f"Terdeteksi {summary.total_fillers} lexical fillers ({summary.fillers_per_min:.1f}/menit), "
                    f"terbanyak: {top_str}. Ganti kebiasaan ini dengan jeda hening 0,5 detik atau transisi "
                    "seperti 'in addition' / 'for instance'."
                ),
            })
        else:
            items.append({
                "category": "Lexical Fillers",
                "level": "warning",
                "message": (
                    f"Terdeteksi {summary.total_fillers} lexical fillers ({top_str}). "
                    "Jumlahnya masih tergolong ringan, namun usahakan tidak mengulang kata yang sama berturut-turut."
                ),
            })

    # 3. Evaluasi Hesitation / Long Pauses
    if summary.pause_count == 0:
        items.append({
            "category": "Pause & Hesitation",
            "level": "good",
            "message": "Alur bicaramu lancar tanpa jeda panjang (>=1,5 detik). Pertahankan kesinambungan ide ini.",
        })
    elif summary.pause_count <= 2:
        longest = max(summary.long_pauses)
        items.append({
            "category": "Pause & Hesitation",
            "level": "warning",
            "message": (
                f"Ada {summary.pause_count} jeda panjang (terlama {longest:.1f} detik). "
                "Wajar untuk berpikir sebentar, tapi usahakan jeda tetap di bawah 1,5 detik agar fluency tidak turun."
            ),
        })
    else:
        longest = max(summary.long_pauses)
        items.append({
            "category": "Pause & Hesitation",
            "level": "alert",
            "message": (
                f"Tercatat {summary.pause_count} jeda panjang (terlama {longest:.1f} detik). "
                "Untuk mencegah kehabisan ide di tengah jawaban, gunakan kerangka PREP (Point – Reason – Example – Point)."
            ),
        })

    # 4. Perbandingan Progres dengan Sesi Sebelumnya (jika ada)
    if previous_session and summary.total_words > 0:
        prev_wpm = previous_session.get("wpm", 0)
        prev_fillers = previous_session.get("total_fillers", 0)
        prev_pauses = previous_session.get("pause_count", 0)

        diff_wpm = wpm - prev_wpm
        diff_fillers = summary.total_fillers - prev_fillers
        diff_pauses = summary.pause_count - prev_pauses

        items.append({
            "category": "Progress vs Sesi Sebelumnya",
            "level": "good" if (diff_fillers <= 0 and diff_pauses <= 0) else "warning",
            "message": (
                f"WPM: {prev_wpm} → {wpm} ({diff_wpm:+.1f}) | "
                f"Fillers: {prev_fillers} → {summary.total_fillers} ({diff_fillers:+d}) | "
                f"Long Pauses: {prev_pauses} → {summary.pause_count} ({diff_pauses:+d})."
            ),
        })

    return items