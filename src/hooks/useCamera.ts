'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import type { CameraErrorInfo } from '@/types';
import {
  CameraSetupError,
  classifyCameraError,
  stopMediaStream,
  waitForLoadedMetadata,
} from '@/lib/camera/mediaStream';

type FacingMode = 'environment' | 'user';

export function useCamera() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const requestTokenRef = useRef(0);
  const mountedRef = useRef(true);
  const [isActive, setIsActive] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [error, setError] = useState<CameraErrorInfo | null>(null);
  const [facingMode, setFacingMode] = useState<FacingMode>('environment');
  // Phone flashlight, where the browser exposes it (Chrome on Android; not
  // every iPhone browser does, and then no button is shown).
  const [torchSupported, setTorchSupported] = useState(false);
  const [torchOn, setTorchOn] = useState(false);

  const releaseCurrentStream = useCallback((updateState: boolean) => {
    const stream = streamRef.current;
    streamRef.current = null;
    stopMediaStream(stream);
    if (videoRef.current) videoRef.current.srcObject = null;
    if (updateState && mountedRef.current) {
      setIsActive(false);
      setIsStarting(false);
      setTorchOn(false);
      setTorchSupported(false);
    }
  }, []);

  const invalidatePendingRequest = useCallback(() => {
    requestTokenRef.current++;
  }, []);

  const startCamera = useCallback(async (mode: FacingMode = facingMode) => {
    const requestToken = ++requestTokenRef.current;
    releaseCurrentStream(false);
    setIsActive(false);
    setIsStarting(true);
    setError(null);

    let acquiredStream: MediaStream | null = null;
    try {
      if (!window.isSecureContext) {
        throw new CameraSetupError(
          'insecure-context',
          'มือถือจริงต้องเปิดหน้านี้ผ่าน HTTPS จึงจะใช้กล้องได้'
        );
      }
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new CameraSetupError(
          'unsupported',
          'เบราว์เซอร์นี้ไม่รองรับการเปิดกล้อง กรุณาใช้ Safari หรือ Chrome รุ่นปัจจุบัน'
        );
      }

      const constraintsFor = (width: number, height: number): MediaStreamConstraints[] => [
        { video: { facingMode: { exact: mode }, width: { ideal: width }, height: { ideal: height } }, audio: false },
        { video: { facingMode: { ideal: mode }, width: { ideal: width }, height: { ideal: height } }, audio: false },
        { video: true, audio: false },
      ];
      const acquire = async (attempts: MediaStreamConstraints[]): Promise<MediaStream> => {
        let lastError: unknown = null;
        for (const constraints of attempts) {
          try {
            return await navigator.mediaDevices.getUserMedia(constraints);
          } catch (attemptError) {
            lastError = attemptError;
            const errorName = attemptError && typeof attemptError === 'object' && 'name' in attemptError
              ? String(attemptError.name)
              : '';
            if (errorName === 'NotAllowedError' || errorName === 'SecurityError') break;
          }
        }
        throw lastError ?? new Error('Camera unavailable');
      };

      // 1080p sharpens the card; slow phones may not start it in time, so a
      // stalled 1080p stream is retried once at 720p before giving up.
      const resolutions: Array<[number, number]> = [[1920, 1080], [1280, 720]];
      for (let attempt = 0; attempt < resolutions.length; attempt++) {
        const [width, height] = resolutions[attempt];
        acquiredStream = await acquire(constraintsFor(width, height));

        if (!mountedRef.current || requestToken !== requestTokenRef.current) {
          stopMediaStream(acquiredStream);
          return;
        }
        const video = videoRef.current;
        if (!video) {
          throw new CameraSetupError('playback-failed', 'ไม่พบพื้นที่แสดงภาพจากกล้อง');
        }

        streamRef.current = acquiredStream;
        video.srcObject = acquiredStream;
        video.setAttribute('playsinline', 'true');
        video.muted = true;
        // Start playback right away: some Android browsers hold back the
        // frame size until the element is playing.
        const playing = video.play().catch(() => undefined);
        try {
          await waitForLoadedMetadata(video, attempt === 0 ? 6000 : 8000);
        } catch (metadataError) {
          const timedOut = metadataError instanceof CameraSetupError && metadataError.code === 'metadata-timeout';
          if (!timedOut || attempt === resolutions.length - 1) throw metadataError;
          stopMediaStream(acquiredStream);
          if (streamRef.current === acquiredStream) streamRef.current = null;
          if (video.srcObject === acquiredStream) video.srcObject = null;
          acquiredStream = null;
          continue;
        }
        if (!mountedRef.current || requestToken !== requestTokenRef.current) {
          stopMediaStream(acquiredStream);
          if (streamRef.current === acquiredStream) streamRef.current = null;
          if (video.srcObject === acquiredStream) video.srcObject = null;
          return;
        }
        await playing;
        await video.play();
        if (video.videoWidth <= 0 || video.videoHeight <= 0) {
          throw new CameraSetupError('metadata-timeout', 'กล้องยังไม่ส่งขนาดภาพที่ใช้งานได้');
        }
        break;
      }
      if (!acquiredStream) throw new CameraSetupError('metadata-timeout', 'กล้องตอบสนองช้าเกินไป');

      const videoTrack = acquiredStream.getVideoTracks()[0];
      const actualFacing = videoTrack?.getSettings().facingMode;
      const resolvedFacing: FacingMode =
        actualFacing === 'user' || actualFacing === 'environment'
          ? actualFacing
          : mode;
      videoTrack?.addEventListener('ended', () => {
        if (streamRef.current !== acquiredStream || !mountedRef.current) return;
        releaseCurrentStream(true);
        setError({ code: 'in-use', message: 'กล้องหยุดทำงาน กรุณาเปิดกล้องใหม่อีกครั้ง' });
      }, { once: true });

      if (mountedRef.current && requestToken === requestTokenRef.current) {
        setFacingMode(resolvedFacing);
        setIsActive(true);
        const capabilities = videoTrack?.getCapabilities?.() as (MediaTrackCapabilities & { torch?: boolean }) | undefined;
        setTorchSupported(!!capabilities?.torch);
        setTorchOn(false);
      }
    } catch (cameraError) {
      if (acquiredStream) stopMediaStream(acquiredStream);
      if (streamRef.current === acquiredStream) streamRef.current = null;
      if (videoRef.current?.srcObject === acquiredStream) videoRef.current.srcObject = null;
      if (mountedRef.current && requestToken === requestTokenRef.current) {
        setError(classifyCameraError(cameraError, window.isSecureContext));
        setIsActive(false);
      }
    } finally {
      if (mountedRef.current && requestToken === requestTokenRef.current) setIsStarting(false);
    }
  }, [facingMode, releaseCurrentStream]);

  const stopCamera = useCallback(() => {
    invalidatePendingRequest();
    releaseCurrentStream(true);
  }, [invalidatePendingRequest, releaseCurrentStream]);

  const toggleTorch = useCallback(async () => {
    const track = streamRef.current?.getVideoTracks()[0];
    if (!track) return;
    const next = !torchOn;
    try {
      await track.applyConstraints({ advanced: [{ torch: next } as MediaTrackConstraintSet] });
      if (mountedRef.current) setTorchOn(next);
    } catch {
      // The camera refused (busy, or no torch after all): hide the button.
      if (mountedRef.current) {
        setTorchSupported(false);
        setTorchOn(false);
      }
    }
  }, [torchOn]);

  const flipCamera = useCallback(() => {
    const newMode: FacingMode = facingMode === 'environment' ? 'user' : 'environment';
    void startCamera(newMode);
  }, [facingMode, startCamera]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      invalidatePendingRequest();
      releaseCurrentStream(false);
    };
  }, [invalidatePendingRequest, releaseCurrentStream]);

  return {
    videoRef,
    isActive,
    isStarting,
    error,
    facingMode,
    startCamera,
    stopCamera,
    flipCamera,
    torchSupported,
    torchOn,
    toggleTorch,
  };
}
