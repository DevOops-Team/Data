from test_measure import event, T


def test_origin_requires_evidence_and_keeps_platform_and_unknown_for_admin(conn, collector_conn):
    from test_collector import run
    from conftest import msg
    refusal = msg('fault.detected', topic='gpu.fault', job_id='U', generation=1, occurred_at=T('01:00'), source='classifier', payload={'category':'app','suggested_action':'refuse','raw':{'log_line':'CUDA out of memory'}})
    run(collector_conn, [refusal, refusal])
    assert conn.execute('SELECT count(*) FROM data.training_refusals').fetchone()[0] == 1
    event(conn, 'fault.detected', T('02:00'), job='P', gen=1, payload={'category': 'infra', 'suggested_action': 'isolate_migrate'})
    event(conn, 'job.failed', T('03:00'), job='X', gen=1, payload={'reason': 'Error'})
    rows = conn.execute('SELECT job_id, origin FROM data.v_ui_incident_events ORDER BY occurred_at').fetchall()
    assert rows == [('U', 'user'), ('P', 'platform'), ('X', 'unknown')]


def test_normal_stop_is_not_a_failure_and_generation_is_preserved(conn):
    event(conn, 'job.stopped', T('01:00'), job='J', gen=1, payload={'restart_reason': 'user'})
    event(conn, 'job.resumed', T('02:00'), job='J', gen=2, payload={'restart_reason': 'user'})
    rows = conn.execute('SELECT event_type, event_class, generation FROM data.v_ui_incident_events ORDER BY occurred_at').fetchall()
    assert rows == [('job.stopped', 'lifecycle', 1), ('job.resumed', 'lifecycle', 2)]


def test_backend_can_read_the_view_but_cannot_read_raw_events(pg_dsn, conn):
    import psycopg
    import pytest
    with psycopg.connect(pg_dsn['backend'], autocommit=True) as reader:
        reader.execute('SELECT * FROM data.v_ui_incident_events').fetchall()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            reader.execute('SELECT * FROM data.events')


def test_generic_failure_or_app_label_never_becomes_user_refusal(conn):
    event(conn, 'job.failed', T('01:00'), job='J', gen=1, payload={'fault_origin': 'user', 'category': 'app'})
    event(conn, 'fault.detected', T('02:00'), job='J', gen=1, payload={'category': 'app', 'suggested_action': 'refuse', 'raw': {'log_line': 'CUDA out of memory'}})
    assert conn.execute("SELECT DISTINCT origin FROM data.v_ui_incident_events").fetchall() == [('unknown',)]


def test_malformed_refusal_keeps_raw_event_but_is_not_exposed_as_user(conn, collector_conn):
    from test_collector import run
    from conftest import msg
    col, _ = run(collector_conn, [msg('fault.detected', topic='gpu.fault', job_id='J', payload={'category':'app','suggested_action':'refuse'})])
    assert col.stats['derive_skipped'] == 1
    assert conn.execute('SELECT count(*) FROM data.events').fetchone()[0] == 1
    assert conn.execute('SELECT origin FROM data.v_ui_incident_events').fetchone()[0] == 'unknown'


def test_refusal_requires_exact_topic_type_category_and_action(conn, collector_conn):
    from test_collector import run
    from conftest import msg
    for overrides in ({'topic':'job.lifecycle'}, {'type_':'fault.held'}, {'payload':{'category':'infra','suggested_action':'refuse'}}, {'payload':{'category':'app','suggested_action':'restart_in_place'}}):
        args={'type_':'fault.detected','topic':'gpu.fault','job_id':'J','generation':1,'payload':{'category':'app','suggested_action':'refuse'}}
        args.update(overrides)
        type_=args.pop('type_')
        run(collector_conn,[msg(type_,**args)])
    assert conn.execute('SELECT count(*) FROM data.training_refusals').fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM data.v_ui_incident_events WHERE origin='user'").fetchone()[0] == 0


def test_non_object_raw_does_not_poison_a_refusal_batch(conn, collector_conn):
    from test_collector import run
    from conftest import msg
    run(collector_conn, [msg('fault.detected', topic='gpu.fault', job_id='J', generation=1,
        payload={'category':'app','suggested_action':'refuse','raw':'invalid raw','reason':'reduce batch'})])
    assert conn.execute('SELECT message FROM data.training_refusals').fetchone()[0] == 'reduce batch'


def test_recovery_action_and_execution_state_are_separate_and_readable(pg_dsn, conn):
    import psycopg
    event(conn, 'recovery.decided', T('01:00'), job='J', gen=2,
          payload={'action': 'FENCE_AND_EVACUATE', 'state': 'RECOVERED', 'stage': 'RESUMING'})
    event(conn, 'recovery.decided', T('02:00'), job='J', gen=2,
          payload={'action': 'RETRY_GROUP', 'state': 'IGNORED'})
    event(conn, 'recovery.decided', T('03:00'), job='J', gen=2, payload={})
    with psycopg.connect(pg_dsn['backend'], autocommit=True) as reader:
        rows = reader.execute('SELECT recovery_action,recovery_state FROM data.v_ui_incident_events ORDER BY occurred_at').fetchall()
    assert rows == [('FENCE_AND_EVACUATE', 'RECOVERED'), ('RETRY_GROUP', 'IGNORED'), ('', '')]


def test_explicit_incident_links_are_exposed_without_assigning_job_or_generation(pg_dsn, conn):
    import psycopg
    event(conn, 'fault.detected', T('01:00'), job=None, gen=None,
          payload={'dedup_key': 'eks-a/node-a/spot'})
    event(conn, 'recovery.held', T('02:00'), job=None, gen=None,
          payload={'source_event_id': 'fault-a', 'fault_event_id': 'fault-a',
                   'recovery_id': 'fault-a', 'dedup_key': 'eks-a/node-a/spot', 'state': 'HOLD'})
    with psycopg.connect(pg_dsn['backend'], autocommit=True) as reader:
        rows = reader.execute('SELECT job_id,generation,source_event_id,fault_event_id,dedup_key FROM data.v_ui_incident_events ORDER BY occurred_at').fetchall()
    assert rows == [(None, None, '', '', 'eks-a/node-a/spot'),
                    (None, None, 'fault-a', 'fault-a', 'eks-a/node-a/spot')]
