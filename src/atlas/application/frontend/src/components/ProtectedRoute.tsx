import { Navigate, useLocation } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

export function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { user, loading, configured } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <div className="min-h-screen bg-navy-900 text-foreground flex items-center justify-center">
        <div className="flex flex-col items-center gap-4">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-electric-blue/90 to-blue-600 text-navy-950 shadow-glow">
            <span className="text-lg font-bold tracking-tight">A</span>
          </div>
          <div className="flex items-center gap-2 text-sm text-muted-foreground">
            <span className="h-2 w-2 rounded-full bg-electric-blue pulse-soft" />
            <span>Loading workspace...</span>
          </div>
        </div>
      </div>
    );
  }

  // If Supabase isn't configured, allow access but the app will surface the issue.
  // This keeps local dev from hard-locking when env isn't set yet.
  if (!configured) {
    return <>{children}</>;
  }

  if (!user) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  return <>{children}</>;
}
