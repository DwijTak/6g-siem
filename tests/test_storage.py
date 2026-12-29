from database.storage import fetch_events, init_db, log_event, update_event_status


def test_storage_crud(tmp_path):
    db_file = tmp_path / "test_wids.db"
    init_db(db_file)

    eid = log_event(
        {
            "binary_result": "INTRUSION DETECTED",
            "attack_type": "BARRAGE",
            "detection_method": "RULE_BASED",
            "severity": "CRITICAL",
            "confidence": None,
        },
        {"global_mean_power": 11.2, "pilot_data_ratio": 1.0, "flagged_sc_ratio": 0.0},
        channel_model="AWGN",
        ground_truth="BARRAGE",
        db_path=db_file,
    )
    assert eid == 1

    events = fetch_events(attack_filter="BARRAGE", db_path=db_file)
    assert len(events) == 1
    assert events[0]["status"] == "NEW"

    update_event_status(eid, "RESOLVED", db_path=db_file)
    updated = fetch_events(status_filter="RESOLVED", db_path=db_file)
    assert len(updated) == 1
    assert updated[0]["id"] == eid
