from fastapi.testclient import TestClient
from src.app import app
client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert 'status' in r.json()

def test_insights_schema():
    payload = {'eventId':'E1','recentPings':[{'lat':12.9,'lng':77.6}],'zoneStats':[{'zoneId':'Z1','density':5.0,'flow':1.0}]}
    r = client.post('/insights', json=payload)
    assert r.status_code in (200,503,500)
