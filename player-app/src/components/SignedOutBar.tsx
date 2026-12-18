import { useSignedOut } from "../data/session";

/** Access signed you out mid-visit (data/session.ts): one tap signs you back in, on the same page. */
export function SignedOutBar() {
  const signedOut = useSignedOut();
  if (!signedOut) return null;
  return (
    <div className="signed-out" role="alert">
      <p className="signed-out-text">
        <strong>{"You've been signed out."}</strong> Your progress and taps are safe on this phone.
      </p>
      <button type="button" className="btn btn-sm btn-blue" onClick={() => window.location.reload()}>
        Sign in again
      </button>
    </div>
  );
}
