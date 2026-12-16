/**
 * Success feedback when a measurement is saved: a short vibration and a beep,
 * so the user holding the phone over the foot knows it is done without
 * watching the screen. Both are best effort: iOS Safari has no vibration,
 * and browsers only allow sound after a tap, so unlockFeedbackAudio() must
 * run inside one (the start button).
 */

let audioContext: AudioContext | null = null;

export function unlockFeedbackAudio(): void {
  try {
    if (typeof window === 'undefined') return;
    const Context = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Context) return;
    audioContext ??= new Context();
    if (audioContext.state === 'suspended') void audioContext.resume();
  } catch {
    audioContext = null;
  }
}

function beep(context: AudioContext, frequency: number, start: number, duration: number): void {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  oscillator.type = 'sine';
  oscillator.frequency.value = frequency;
  gain.gain.setValueAtTime(0.0001, start);
  gain.gain.exponentialRampToValueAtTime(0.25, start + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
  oscillator.connect(gain).connect(context.destination);
  oscillator.start(start);
  oscillator.stop(start + duration + 0.02);
}

export function playSuccessFeedback(): void {
  try {
    navigator.vibrate?.([80, 60, 120]);
  } catch {
    // Not supported: ignore.
  }
  try {
    if (!audioContext || audioContext.state !== 'running') return;
    const now = audioContext.currentTime;
    beep(audioContext, 880, now, 0.12);
    beep(audioContext, 1320, now + 0.14, 0.18);
  } catch {
    // Sound is optional.
  }
}
