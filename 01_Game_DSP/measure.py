"""Estimate the first reflection, or multiple returns with a synchronized blank, at 48 kHz."""
from pathlib import Path
import sys,os

os.environ.setdefault('OMP_NUM_THREADS','2')
from echobat.dsp.pulse import single
import argparse,json
from dataclasses import replace
import numpy as np
from scipy.io import wavfile
from echobat.dsp.template import trim
from echobat.dsp.noise import welch

from echobat.config import SPEED_OF_SOUND

def mono(path):
    rate,x=wavfile.read(path)
    if rate!=48000 or x.ndim!=1 or not np.isfinite(x).all():
        raise ValueError("Use finite, mono 48 kHz files.")
    if x.dtype.kind=='i':
        return x.astype(float)/(-np.iinfo(x.dtype).min)
    if x.dtype==np.uint8:return (x.astype(float)-128)/128
    return x.astype(float)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe",help="Exact transmitted samples, excluding pre-roll")
    parser.add_argument("recording",help="Synchronized receive window")
    parser.add_argument("noise",help="Background recorded at unchanged gain")
    parser.add_argument("--pre",type=int,required=True,help="Sample offset of the direct copy of the probe")
    parser.add_argument("--range-m",type=float,default=5.)
    parser.add_argument('--blank',help='Optional synchronized direct-only channel WAV at the same gain')
    args=parser.parse_args()
    x,y,bg=map(mono,[args.probe,args.recording,args.noise])
    if len(x)<32 or len(bg)<32 or args.pre<0 or args.range_m<=0:
        parser.error("Check probe, background, timing and range")
    # Use the actual transmitted waveform, without re-windowing or rescaling.
    t=replace(trim(x,48000,0.,preprocessed=True),samples=x)
    cap=round(args.range_m*2*48000/SPEED_OF_SOUND)
    n=args.pre+len(x)+cap
    if len(y)<n:parser.error(f"Need at least {n} receive samples")
    if args.blank:
        from echobat.dsp.hybrid import auto_batch
        blank=mono(args.blank)
        if len(blank)<n:parser.error('The direct-only reference is shorter than the measurement window')
        beam,=auto_batch(y[None,:n],t,[0.],args.pre,cap,welch(bg,48000),bg.std(),
                         direct_reference=blank[:n])
        print(json.dumps({'first_estimate_samples':beam.pulse_lag,
                          'calibrated_cm':[float(hit.distance*100) for hit in beam.detections]}))
        return
    lag=single(y[:n],t,args.pre,cap,welch(bg,48000),bg.std())
    print(json.dumps({"lag_samples":lag,"range_cm":None if lag is None else lag*34300/96000}))
if __name__=="__main__":main()
