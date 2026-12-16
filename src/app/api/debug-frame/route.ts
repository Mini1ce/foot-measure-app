import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

/**
 * Development only: a phone on the LAN posts the live camera frame it could
 * not measure, so it can be replayed offline (scripts/evaluate-validation.cjs)
 * exactly as the phone saw it. Frames are written to .debug-frames/ on this
 * computer (git-ignored) and go nowhere else. Production builds answer 404.
 *
 * Body: multipart form with `record` (validation record JSON without the
 * image) and `frame` (the PNG). Binary upload keeps the phone from building
 * a multi-megabyte base64 string in memory.
 */
const MAX_BYTES = 40 * 1024 * 1024;

export async function POST(request: Request) {
  if (process.env.NODE_ENV !== 'development') {
    return new Response('Not found', { status: 404 });
  }
  const length = Number(request.headers.get('content-length') ?? 0);
  if (length > MAX_BYTES) return Response.json({ error: 'too large' }, { status: 413 });
  let record: { capture?: Record<string, unknown> | null };
  let frame: File;
  try {
    const form = await request.formData();
    record = JSON.parse(String(form.get('record')));
    const file = form.get('frame');
    if (!(file instanceof File) || file.size === 0) throw new Error('missing frame');
    frame = file;
  } catch (error) {
    return Response.json({ error: String(error) }, { status: 400 });
  }
  const bytes = Buffer.from(await frame.arrayBuffer());
  if (!record.capture) return Response.json({ error: 'missing capture' }, { status: 400 });
  record.capture.frameImage = `data:image/png;base64,${bytes.toString('base64')}`;
  const directory = path.join(process.cwd(), '.debug-frames');
  await mkdir(directory, { recursive: true });
  const name = `frame-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
  await writeFile(
    path.join(directory, name),
    JSON.stringify({ schema: 'foot-measure-validation/v1', exportedAt: new Date().toISOString(), records: [record] })
  );
  return Response.json({ saved: name, bytes: bytes.length });
}
