# Run offline with no physical microphone, speakers or camera.
from pathlib import Path
import os,sys,unittest,tempfile
base=Path(__file__).resolve().parent.parent
os.environ.update(SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(base/'03_Gesture')]+[str(base/f/'tests') for f in ('01_Game_DSP','02_Voice','03_Gesture')]
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['ECHOBAT_DATA_DIR']=tmp
        suite=unittest.defaultTestLoader.loadTestsFromNames(['test_fast', 'test_pulse_shared', 'test_nocturne', 'test_mic_routes', 'test_ducking', 'test_duet_field', 'test_night', 'test_vigil', 'test_prism', 'test_echo_lab', 'test_research', 'test_voice', 'test_multipath', 'test_echo_rune', 'test_dsp', 'test_gesture_logic', 'test_team', 'test_voice_brake', 'test_voice_feedback', 'test_warden', 'test_ember'])
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(int(not result.wasSuccessful()))
