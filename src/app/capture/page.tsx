import { redirect } from 'next/navigation';

/** Photo mode's trial address; it is the main page now. */
export default function CapturePage() {
  redirect('/measure');
}
