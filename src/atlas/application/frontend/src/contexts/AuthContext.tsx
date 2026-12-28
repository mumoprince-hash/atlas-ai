import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { Session, User } from "@supabase/supabase-js";
import { isSupabaseConfigured, supabase } from "../lib/supabase";
import { rememberUserEmail, setWhopOwnerKey, whopApi, whopOwnerKey } from "../services/api";

type AuthContextType = {
  user: User | null;
  session: Session | null;
  loading: boolean;
  configured: boolean;
  email: string | null;
  whopSetupError: string | null;
  signIn: (email: string, password: string) => Promise<{ error: string | null }>;
  signUp: (
    email: string,
    password: string,
    fullName?: string
  ) => Promise<{ error: string | null; needsEmailConfirmation: boolean }>;
  signOut: () => Promise<void>;
  provisionWhopAccount: () => Promise<{ error: string | null }>;
};

const AuthContext = createContext<AuthContextType | undefined>(undefined);

// Local-account fallback when Supabase env vars are absent (local dev / demos).
// Registered users still get a distinct owner key and their own Whop subaccount.
const LOCAL_USERS_KEY = "atlas_local_users";
const LOCAL_SESSION_KEY = "atlas_local_session";

type LocalUser = {
  id: string;
  email: string;
  fullName: string;
  passwordHash: string;
  createdAt: string;
};

type LocalSession = { id: string; email: string; fullName: string };

function readLocalUsers(): LocalUser[] {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(LOCAL_USERS_KEY) || "[]");
    return Array.isArray(parsed) ? (parsed as LocalUser[]) : [];
  } catch {
    return [];
  }
}

function readLocalSession(): LocalSession | null {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(LOCAL_SESSION_KEY) || "null");
    return parsed && typeof parsed.id === "string" && typeof parsed.email === "string"
      ? (parsed as LocalSession)
      : null;
  } catch {
    return null;
  }
}

function localUserFromSession(local: LocalSession): User {
  return {
    id: local.id,
    email: local.email,
    user_metadata: { full_name: local.fullName },
    app_metadata: { provider: "local" },
    aud: "authenticated",
    role: "authenticated",
    created_at: new Date().toISOString(),
  } as User;
}

async function hashPassword(password: string): Promise<string> {
  if (typeof crypto !== "undefined" && crypto.subtle) {
    const data = new TextEncoder().encode(`atlas:${password}`);
    const digest = await crypto.subtle.digest("SHA-256", data);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }
  return `plain_${password}`;
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [whopSetupError, setWhopSetupError] = useState<string | null>(null);
  const provisionedUsers = useRef(new Set<string>());

  // Bind every API call to this user's identity and email so Whop can
  // auto-provision a dedicated subaccount from inside ATLAS.
  const bindIdentity = useCallback((id: string | null, email?: string | null, title?: string | null) => {
    if (id) setWhopOwnerKey(id);
    else whopOwnerKey();
    rememberUserEmail(email, title);
  }, []);

  // Whop powers real trading accounts inside ATLAS. Provision a subaccount on
  // sign-in/sign-up in both Supabase and local modes; if the key is missing or
  // Whop rejects the email, surface the error in the UI so the user can fix it.
  const ensureWhopSubaccount = useCallback(
    async (email?: string, title?: string) => {
      const resolvedEmail = email || "";
      if (!resolvedEmail) return { error: "Account email is required for Whop setup." };
      try {
        await whopApi.signup({ email: resolvedEmail, title });
        setWhopSetupError(null);
        return { error: null };
      } catch (err: any) {
        const message = err?.message || "Could not create your Whop trading account.";
        setWhopSetupError(message);
        return { error: message };
      }
    },
    []
  );

  const activateUser = useCallback(
    (nextUser: User | null, nextSession: Session | null = null) => {
      const title = (nextUser?.user_metadata?.full_name as string | undefined) || undefined;
      bindIdentity(nextUser?.id ?? null, nextUser?.email, title);
      setSession(nextSession);
      setUser(nextUser);
      if (nextUser?.id && !provisionedUsers.current.has(nextUser.id)) {
        provisionedUsers.current.add(nextUser.id);
        void ensureWhopSubaccount(nextUser.email ?? undefined, title);
      }
    },
    [bindIdentity, ensureWhopSubaccount]
  );

  useEffect(() => {
    const localSession = readLocalSession();
    if (!isSupabaseConfigured) {
      activateUser(localSession ? localUserFromSession(localSession) : null);
      setLoading(false);
      return;
    }

    let mounted = true;

    supabase.auth.getSession().then(({ data, error }) => {
      if (!mounted) return;
      if (error) {
        console.error("Failed to get session:", error.message);
      }
      const active = data.session?.user ?? (localSession ? localUserFromSession(localSession) : null);
      activateUser(active, data.session ?? null);
      setLoading(false);
    });

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      const nextUser = nextSession?.user ?? null;
      const activeLocal = readLocalSession();
      if (!nextUser && activeLocal) {
        // Preserve an active local session if Supabase reports no session.
        activateUser(localUserFromSession(activeLocal), null);
      } else {
        activateUser(nextUser, nextSession);
      }
      setLoading(false);
    });

    return () => {
      mounted = false;
      subscription.unsubscribe();
    };
  }, [activateUser, bindIdentity]);

  const signIn = useCallback(
    async (email: string, password: string) => {
      const normalizedEmail = email.trim().toLowerCase();
      if (!isSupabaseConfigured) {
        const match = readLocalUsers().find((u) => u.email === normalizedEmail);
        if (!match || match.passwordHash !== (await hashPassword(password))) {
          return { error: "Invalid email or password." };
        }
        const local: LocalSession = { id: match.id, email: match.email, fullName: match.fullName };
        window.localStorage.setItem(LOCAL_SESSION_KEY, JSON.stringify(local));
        activateUser(localUserFromSession(local));
        return { error: null };
      }
      const { data, error } = await supabase.auth.signInWithPassword({ email: normalizedEmail, password });
      if (error) return { error: error.message };
      activateUser(data.user ?? null, data.session);
      return { error: null };
    },
    [activateUser]
  );

  const signUp = useCallback(
    async (email: string, password: string, fullName?: string) => {
      const normalizedEmail = email.trim().toLowerCase();
      if (!isSupabaseConfigured) {
        const users = readLocalUsers();
        if (users.some((u) => u.email === normalizedEmail)) {
          return { error: "An account with this email already exists.", needsEmailConfirmation: false };
        }
        const id =
          typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
            ? `local_${crypto.randomUUID()}`
            : `local_${Date.now()}_${Math.random().toString(36).slice(2)}`;
        const created: LocalUser = {
          id,
          email: normalizedEmail,
          fullName: fullName?.trim() || "",
          passwordHash: await hashPassword(password),
          createdAt: new Date().toISOString(),
        };
        window.localStorage.setItem(LOCAL_USERS_KEY, JSON.stringify([...users, created]));
        const local: LocalSession = { id: created.id, email: created.email, fullName: created.fullName };
        window.localStorage.setItem(LOCAL_SESSION_KEY, JSON.stringify(local));
        activateUser(localUserFromSession(local));
        return { error: null, needsEmailConfirmation: false };
      }
      const { data, error } = await supabase.auth.signUp({
        email: normalizedEmail,
        password,
        options: {
          data: fullName ? { full_name: fullName } : undefined,
        },
      });
      if (error) {
        return { error: error.message, needsEmailConfirmation: false };
      }
      // When email confirmation is enabled, Supabase returns a user with no session.
      // Provision only with an active session so ownership is bound to the user ID.
      const needsEmailConfirmation = !data.session;
      if (data.session) {
        activateUser(data.user ?? null, data.session);
      }
      return { error: null, needsEmailConfirmation };
    },
    [activateUser]
  );

  const signOut = useCallback(async () => {
    window.localStorage.removeItem(LOCAL_SESSION_KEY);
    if (isSupabaseConfigured) {
      await supabase.auth.signOut();
    }
    bindIdentity(null, null, null);
    provisionedUsers.current.clear();
    setWhopSetupError(null);
    setUser(null);
    setSession(null);
  }, [bindIdentity]);

  const provisionWhopAccount = useCallback(async () => {
    return ensureWhopSubaccount(user?.email ?? undefined, (user?.user_metadata?.full_name as string | undefined) || undefined);
  }, [ensureWhopSubaccount, user]);

  const value = useMemo<AuthContextType>(
    () => ({
      user,
      session,
      loading,
      configured: isSupabaseConfigured,
      email: user?.email ?? null,
      whopSetupError,
      signIn,
      signUp,
      signOut,
      provisionWhopAccount,
    }),
    [user, session, loading, whopSetupError, signIn, signUp, signOut, provisionWhopAccount]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return ctx;
}
