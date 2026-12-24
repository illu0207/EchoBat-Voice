"""In-memory push-to-talk routing. Audio is never written to disk."""
from collections import deque
from threading import Event,Lock
from time import perf_counter
import numpy as np
from .voice import Microphone

class Take:
    def __init__(self, fs, history):
        self.fs=fs
        self.frames=list(history)
        self.done=Event()
        self.tail=None
        self.stop_at=0.
        self.dropped=False

    def finish(self):
        self.done.set()

    def audio(self):
        # Never block the UI on a disconnected device.
        self.done.wait(.14)
        frames=self.frames[:]
        return np.concatenate(frames)[:3*self.fs] if frames else np.empty(0,'f')


class RoutedMicrophone(Microphone):
    def __init__(self):
        super().__init__()
        self._lock=Lock()
        self._take=None
        self._history=deque(maxlen=12)
        self._guard=0.

    def callback(self,indata,frames,time,status):
        with self._lock:
            now=perf_counter()
            t=self._take
            if t and t.tail is not None and now>=t.stop_at:
                t.finish()
                self._take=t=None
            if t is not None:
                if status:
                    self.warning=str(status)
                    t.dropped=True
                if len(t.frames)<300:
                    t.frames.append(indata[:,0].copy())
                if t.tail is not None:
                    t.tail-=frames
                    if t.tail<=0 or len(t.frames)>=300:
                        t.finish()
                        self._take=None
                return
            if now>=self._guard and not self.detector.calibrating:
                self._history.append(indata[:,0].copy())
            super().callback(indata,frames,time,status)

    def cut(self,until):
        # Called on the UI thread when speaker playback starts.
        with self._lock:
            self._history.clear()
            self._guard=max(self._guard,until)
        self.poll(armed=False)
        self.detector.reset()

    def begin_word(self):
        with self._lock:
            if self._take:self._take.finish()
            history=self._history if perf_counter()>=self._guard else ()
            self._take=Take(self.detector.fs,history)
            self._history.clear()
            t=self._take
        # Voice now goes directly to t, not through the 20-frame scan queue.
        self.poll(armed=False)
        self.detector.reset()
        return t

    def end_word(self,t):
        with self._lock:
            self._guard=max(self._guard,perf_counter()+.45)
            self._history.clear()
            if self._take is t:
                t.tail=round(.08*t.fs)
                t.stop_at=perf_counter()+.12
            else:t.finish()

    def abort_word(self):
        with self._lock:
            if self._take:self._take.finish()
            self._take=None
            self._history.clear()
            self._guard=perf_counter()+.45
        self.detector.reset()

    def close(self):
        self.abort_word()
        super().close()
        with self._lock:
            self._history.clear()
            self._guard=0.

