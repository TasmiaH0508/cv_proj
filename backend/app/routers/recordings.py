from fastapi import APIRouter

router = APIRouter(prefix='/recordings')

@router.post('/start')
def start_recording():
    return {'status': 'recording has started'}

@router.post('/{recording_id}/stop')
def stop_recording(recording_id):
    return {'recording id': recording_id}

@router.get('/{recording_id}/prediction')
def get_prediction():
    return {'status': 'prediction is being generated'}