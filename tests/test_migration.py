from sqlalchemy import create_engine, text, inspect

import app.db as db


def test_predictions_migration(tmp_path, monkeypatch):
    database_url = f"sqlite:///{tmp_path / 'migration.db'}"

    old_engine = create_engine(database_url)

    with old_engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE predictions (
                id TEXT PRIMARY KEY,
                conversation_id TEXT,
                message TEXT NOT NULL,
                intent TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_version TEXT NOT NULL,
                handoff INTEGER DEFAULT 0,
                handoff_reason TEXT,
                llm_status TEXT DEFAULT 'pending',
                llm_response TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))

        conn.execute(text("""
            INSERT INTO predictions (
                id, message, intent,
                confidence, model_version
            )
            VALUES (
                'historica-001',
                'No tengo internet',
                'falla_conexion',
                0.75,
                'modelo-anterior'
            )
        """))

    old_engine.dispose()

    monkeypatch.setattr(db, "DATABASE_URL", database_url)
    monkeypatch.setattr(db, "_engine", None)

    migrated_engine = db.engine()

    try:
        columns = {
            column["name"]
            for column in inspect(migrated_engine).get_columns(
                "predictions"
            )
        }

        assert "model_source" in columns
        assert "fallback" in columns

        prediction = db.get_prediction("historica-001")

        assert prediction is not None
        assert prediction["intent"] == "falla_conexion"
        assert prediction["model_source"] is None
        assert prediction["fallback"] is None

        metrics = db.dashboard_data()

        assert metrics["predicciones"] == 1
        assert metrics["predicciones_origen_desconocido"] == 1
        assert metrics["predicciones_evaluadas_fallback"] == 0
        assert metrics["tasa_fallback"] is None

    finally:
        migrated_engine.dispose()