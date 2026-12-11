from pathlib import Path
from conftest import msg
from test_collector import run


def test_placement_view_keeps_only_scoped_watcher_observations(conn, collector_conn):
    sql = (Path(__file__).resolve().parents[2] / 'db/028_ui_job_placements.sql').read_text()
    conn.execute(sql)
    conn.execute(sql)
    payload = dict(placement_cluster='eks-a', placement_generation=1,
                   jobset_name='job-J-g0001', jobset_uid='manager-uid',
                   active_nodes=['node-a', 'node-b'], recovery_id='fault')
    for eid, source, changed in [('good', 'job-watcher', {}),
                                 ('wrong-source', 'other', {}),
                                 ('wrong-generation', 'job-watcher', {'placement_generation': 2}),
                                 ('wrong-jobset', 'job-watcher', {'jobset_name': 'job-other-g0001'}),
                                 ('no-identity', 'job-watcher', {'jobset_uid': ''})]:
        run(collector_conn, [msg('job.placement', event_id=eid, source=source,
                                job_id='J', generation=1, payload={**payload, **changed})])
    rows = conn.execute('SELECT event_id,job_id,generation,cluster,nodes,jobset_uid,recovery_id FROM data.v_ui_job_placements').fetchall()
    assert rows == [('good', 'J', 1, 'eks-a', ['node-a', 'node-b'], 'manager-uid', 'fault')]
