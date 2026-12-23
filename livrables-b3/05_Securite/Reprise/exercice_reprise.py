#!/usr/bin/env python3
"""Exercice local non destructif sur une copie d'une base de référence SQLite."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import time
import uuid
from sqlite_maintenance import backup, event, file_hash, inspect, now, restore, write_new_json


def execute(reference, output):
    reference = Path(reference).resolve(strict=True)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    run_id = str(uuid.uuid4())
    journal = output / "journal.jsonl"
    initial_hash = file_hash(reference)
    initial_info = inspect(reference)
    if initial_info["tables"] != {"observations": 2420}:
        raise ValueError("Cet exercice documente précisément le snapshot B3 de 2 420 lignes")
    active = output / "copie_incident.sqlite"
    shutil.copy2(reference, active)
    event(journal, run_id, "exercise_start", "PASSÉ", scope="local_snapshot_only",
          reference_sha256=initial_hash, rows=initial_info["tables"])
    backup_file = output / "sauvegarde.sqlite"
    manifest = output / "sauvegarde.manifest.json"
    backup_meta = backup(active, backup_file, manifest, journal, run_id)
    with sqlite3.connect(active) as conn:
        conn.execute("DELETE FROM observations WHERE date IN "
                     "(SELECT date FROM observations ORDER BY date DESC LIMIT 10)")
        conn.execute("UPDATE observations SET temp_max=temp_max+1 "
                     "WHERE date=(SELECT MIN(date) FROM observations)")
        conn.commit()
    damaged = inspect(active)
    assert damaged["tables"] == {"observations": 2410}
    assert damaged["logical_sha256"] != initial_info["logical_sha256"]
    event(journal, run_id, "simulated_incident_detected", "PASSÉ",
          reason="Copie locale uniquement : 10 lignes supprimées et 1 valeur modifiée",
          rows=damaged["tables"], logical_sha256=damaged["logical_sha256"])
    restored = output / "restauration.sqlite"
    started = time.perf_counter()
    restored_info = restore(backup_file, manifest, restored, journal, run_id)
    duration = time.perf_counter() - started
    assert restored_info["logical_sha256"] == initial_info["logical_sha256"]
    with sqlite3.connect(restored) as conn:
        stats = conn.execute("SELECT COUNT(*),MIN(date),MAX(date),SUM(rain_tomorrow) "
                             "FROM observations").fetchone()
        expected_columns = [r[1] for r in conn.execute("PRAGMA table_info(observations)")]
        invalid = conn.execute("SELECT COUNT(*) FROM observations WHERE "
                               "rain_tomorrow NOT IN (0,1) OR date IS NULL").fetchone()[0]
    assert invalid == 0
    # Verify a checksum violation is refused before creating the requested file.
    changed_backup = output / "sauvegarde_alteree.sqlite"
    shutil.copy2(backup_file, changed_backup)
    with sqlite3.connect(changed_backup) as conn:
        conn.execute("UPDATE observations SET temp_max=temp_max+1 WHERE date='2020-01-01'")
        conn.commit()
    rejected_target = output / "interdite.sqlite"
    try:
        restore(changed_backup, manifest, rejected_target, journal, run_id)
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("La sauvegarde altérée aurait dû être refusée")
    assert not rejected_target.exists()
    # A successful restore cannot overwrite even its own previous result.
    restored_file_hash = file_hash(restored)
    try:
        restore(backup_file, manifest, restored, journal, run_id)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Une destination existante aurait dû être refusée")
    assert file_hash(restored) == restored_file_hash
    assert file_hash(reference) == initial_hash
    event(journal, run_id, "exercise_completed", "PASSÉ",
          logical_sha256=restored_info["logical_sha256"], rows=restored_info["tables"])
    events = [json.loads(s) for s in journal.read_text().splitlines()]
    assert len(events) == 7
    assert all(e["run_id"] == run_id and e["timestamp_utc"] for e in events)
    result = {
        "case": "S04", "executed_at_utc": now(), "run_id": run_id, "status": "PASSÉ",
        "scope": "Exercice réel de sauvegarde/restauration locale du snapshot B3 en SQLite",
        "production_test": False,
        "reference_sha256_before": initial_hash, "reference_sha256_after": file_hash(reference),
        "logical_sha256_before": initial_info["logical_sha256"],
        "logical_sha256_restored": restored_info["logical_sha256"],
        "backup_sha256": backup_meta["backup_sha256"],
        "restored_file_sha256": restored_file_hash,
        "restored_stats": {"rows": stats[0], "date_min": stats[1], "date_max": stats[2],
                           "rain_tomorrow_sum": stats[3], "invalid_targets": invalid},
        "restored_columns": expected_columns,
        "checks": {
            "source_unchanged": True, "sqlite_integrity_ok": True,
            "schema_and_complete_content_equal": True,
            "simulated_loss_and_alteration_detected": True,
            "altered_backup_refused": True, "existing_destination_protected": True,
            "timestamped_journal_complete": True},
        "restore_duration_seconds": round(duration, 6),
        "duration_scope": "Mesure locale de cet essai uniquement ; aucun objectif RTO/RPO contractualisé",
        "journal_events": len(events), "journal_sha256": file_hash(journal),
        "limitations": ["Aucun basculement ni incident provoqué dans Streamlit Cloud ou Power BI.",
                        "Aucun test de sauvegarde externalisée, rétention ou restauration d’un compte.",
                        "Journal local non centralisé et sans protection contre un administrateur malveillant.",
                        "Le modèle entraîné et la configuration du service ne sont pas couverts par cette restauration."]}
    write_new_json(output / "Resultat_S04.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Dossier de résultat nouveau, refusé s’il existe déjà")
    args = parser.parse_args()
    print(json.dumps(execute(args.reference, args.output), ensure_ascii=False, indent=2))
