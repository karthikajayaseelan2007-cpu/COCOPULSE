import 'dotenv/config';
import express, { type NextFunction, type Request, type Response } from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { z } from 'zod';
import type { Capabilities, User } from './src/types/index.ts';
import { getServerConfig } from './server/config.ts';
import {
  fallbackStore,
  StoreError,
  verifySessionToken,
} from './server/fallbackStore.ts';
import { analyzeCoconutImageWithGemini } from './server/gemini.ts';
import { checkSupabaseHealth } from './server/supabaseClient.ts';
import { supabaseStore } from './server/supabaseStore.ts';

declare global {
  namespace Express {
    interface Request {
      authUser?: User;
    }
  }
}

const useSupabase = () => getServerConfig().supabaseConnected;

function timingSafeSecretMatch(provided: string, expected: string): boolean {
  const hashA = crypto.createHash('sha256').update(provided).digest();
  const hashB = crypto.createHash('sha256').update(expected).digest();
  return crypto.timingSafeEqual(hashA, hashB);
}

function buildCapabilities(): Capabilities {
  const cfg = getServerConfig();
  const hasEnvAdminCreds = Boolean(cfg.superAdminEmail && cfg.superAdminPassword);
  return {
    geminiConfigured: cfg.geminiConfigured,
    customYoloConfigured: cfg.customYoloConfigured,
    supabaseConnected: cfg.supabaseConnected,
    supabaseUrl: cfg.supabaseUrl,
    storageMode: cfg.supabaseConnected ? 'supabase' : 'local_server_fallback',
    needsAdminBootstrap:
      !cfg.supabaseConnected &&
      !cfg.supabaseAuthAvailable &&
      !hasEnvAdminCreds &&
      fallbackStore.needsAdminBootstrap(),
  };
}

function extractBearerToken(req: Request): string | null {
  const header = req.headers.authorization;
  if (header && header.startsWith('Bearer ')) {
    const token = header.slice(7).trim();
    if (token) return token;
  }
  const cookieHeader = req.headers.cookie || '';
  const match = cookieHeader.match(/(?:^|;\s*)cp_session=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : null;
}

function setSessionCookie(res: Response, token: string): void {
  res.cookie('cp_session', token, {
    httpOnly: true,
    secure: true,
    sameSite: 'none',
    path: '/',
    maxAge: 7 * 24 * 60 * 60 * 1000,
    partitioned: true,
  } as express.CookieOptions);
}

function clearSessionCookie(res: Response): void {
  res.clearCookie('cp_session', {
    httpOnly: true,
    secure: true,
    sameSite: 'none',
    path: '/',
    partitioned: true,
  } as express.CookieOptions);
}

async function resolveAuthUser(req: Request): Promise<User | null> {
  const token = extractBearerToken(req);
  if (!token) return null;
  if (useSupabase()) {
    return supabaseStore.verifyTokenAndGetUser(token);
  }
  const verified = verifySessionToken(token);
  if (!verified) return null;
  const user = fallbackStore.getUserById(verified.sub);
  if (!user || user.account_status !== 'active') return null;
  return user;
}

async function requireAuth(req: Request, res: Response, next: NextFunction): Promise<void> {
  try {
    const user = await resolveAuthUser(req);
    if (!user) {
      res.status(401).json({ error: 'Authentication required. Please sign in.' });
      return;
    }
    req.authUser = user;
    next();
  } catch (err) {
    next(err);
  }
}

function requireSuperAdmin(req: Request, res: Response, next: NextFunction): void {
  if (!req.authUser || req.authUser.role !== 'super_admin') {
    res.status(403).json({ error: 'Super Admin authorization required.' });
    return;
  }
  next();
}

function asyncHandler(fn: (req: Request, res: Response) => Promise<void>) {
  return (req: Request, res: Response, next: NextFunction) => {
    fn(req, res).catch(next);
  };
}

// Zod Input Validation Schemas
const registerSchema = z.object({
  name: z.string().trim().min(2, 'Full name must be at least 2 characters').max(120),
  email: z.string().trim().email('Enter a valid email address'),
  password: z
    .string()
    .min(8, 'Password must be at least 8 characters')
    .regex(/[A-Za-z]/, 'Password must include a letter')
    .regex(/[0-9]/, 'Password must include a number'),
  businessName: z.string().trim().max(160).optional(),
  mobile: z.string().trim().max(24).optional(),
  bootstrapAdmin: z.boolean().optional(),
});

const loginSchema = z.object({
  email: z.string().trim().email(),
  password: z.string().min(1),
});

const farmerSchema = z.object({
  farmer_name: z.string().trim().min(2).max(120),
  mobile: z.string().trim().min(6).max(24),
  village: z.string().trim().min(1).max(120),
  district: z.string().trim().min(1).max(120),
  state: z.string().trim().max(80).optional(),
  pin_code: z.string().trim().max(16).optional(),
  address: z.string().trim().max(240).optional(),
  farm_name: z.string().trim().max(140).optional(),
  gps_latitude: z.number().min(-90).max(90).nullable().optional(),
  gps_longitude: z.number().min(-180).max(180).nullable().optional(),
  rate_per_coconut: z.number().positive(),
  notes: z.string().trim().max(500).optional(),
});

const farmSchema = z.object({
  farmer_id: z.string().min(1),
  farm_name: z.string().trim().min(2).max(140),
  gps_latitude: z.number().min(-90).max(90).nullable().optional(),
  gps_longitude: z.number().min(-180).max(180).nullable().optional(),
  address: z.string().trim().max(240).optional(),
  village: z.string().trim().max(120).optional(),
  district: z.string().trim().max(120).optional(),
});

const paymentSchema = z.object({
  session_id: z.string().min(1),
  amount: z.number().positive(),
  payment_method: z.enum(['Cash', 'UPI', 'Bank Transfer', 'Other']),
  payment_date: z.string().optional(),
  reference_number: z.string().max(100).optional(),
  notes: z.string().max(300).optional(),
  allow_adjustment: z.boolean().optional(),
  is_adjustment: z.boolean().optional(),
  idempotency_key: z.string().max(120).optional(),
});

const mediaUploadSchema = z.object({
  file_name: z.string().trim().min(1).max(200),
  file_type: z.string().trim().min(3).max(120),
  category: z.enum([
    'coconut_detection',
    'harvest_verification',
    'farmer_photo',
    'farm_photo',
    'receipt',
    'report',
    'document',
  ]),
  base64_data: z.string().min(8),
  farmer_id: z.string().nullable().optional(),
  farm_id: z.string().nullable().optional(),
  session_id: z.string().nullable().optional(),
});

export function createApp() {
  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '16mb' }));

  // Basic CSRF Origin guard for cookie-authenticated mutating API calls
  app.use('/api', (req, res, next) => {
    if (['POST', 'PUT', 'PATCH', 'DELETE'].includes(req.method)) {
      const hasBearer = Boolean(req.headers.authorization?.startsWith('Bearer '));
      const hasDeviceKey = Boolean(req.headers['x-device-api-key']);
      const hasRequestedWith = Boolean(req.headers['x-requested-with']);
      const origin = req.headers.origin;
      const host = String(req.headers['x-forwarded-host'] || req.headers.host || '');
      if (!hasBearer && !hasDeviceKey && !hasRequestedWith && origin) {
        try {
          const originHost = new URL(origin).host;
          if (host && originHost !== host) {
            res.status(403).json({ error: 'Cross-origin request blocked.' });
            return;
          }
        } catch {
          res.status(403).json({ error: 'Invalid request origin.' });
          return;
        }
      }
    }
    next();
  });

  // Public Health & Capabilities (never exposes secrets)
  app.get(
    '/api/health',
    asyncHandler(async (_req, res) => {
      const health = await checkSupabaseHealth();
      res.json({ ok: true, capabilities: buildCapabilities(), supabase: health });
    }),
  );

  // ---------------- AUTH ROUTES ----------------
  app.get(
    '/api/auth/me',
    asyncHandler(async (req, res) => {
      const user = await resolveAuthUser(req);
      if (!user) {
        res.status(401).json({ error: 'Not signed in.', capabilities: buildCapabilities() });
        return;
      }
      res.json({ user, capabilities: buildCapabilities() });
    }),
  );

  app.post(
    '/api/auth/register',
    asyncHandler(async (req, res) => {
      const parsed = registerSchema.parse(req.body);
      const result = useSupabase()
        ? await supabaseStore.registerUser(parsed)
        : fallbackStore.registerUser(parsed);
      setSessionCookie(res, result.token);
      res.status(201).json({ user: result.user, token: result.token, capabilities: buildCapabilities() });
    }),
  );

  app.post(
    '/api/auth/login',
    asyncHandler(async (req, res) => {
      const parsed = loginSchema.parse(req.body);
      const cfg = getServerConfig();
      const emailLower = parsed.email.trim().toLowerCase();
      const matchesEnvAdmin =
        Boolean(cfg.superAdminEmail && cfg.superAdminPassword) &&
        emailLower === cfg.superAdminEmail &&
        timingSafeSecretMatch(parsed.password, cfg.superAdminPassword);

      let result: { user: User; token: string };
      if (matchesEnvAdmin) {
        result = useSupabase()
          ? await supabaseStore.loginEnvSuperAdmin(emailLower, parsed.password)
          : fallbackStore.loginEnvSuperAdmin(emailLower, parsed.password);
      } else if (useSupabase()) {
        result = await supabaseStore.loginUser(parsed.email, parsed.password);
      } else {
        try {
          result = fallbackStore.loginUser(parsed.email, parsed.password);
        } catch (localErr) {
          if (cfg.supabaseAuthAvailable) {
            const verified = await supabaseStore.verifySupabaseAuthUser(
              parsed.email,
              parsed.password,
            );
            if (verified.user.role === 'super_admin') {
              result = fallbackStore.loginEnvSuperAdmin(verified.user.email, parsed.password);
            } else {
              throw localErr;
            }
          } else {
            throw localErr;
          }
        }
      }
      setSessionCookie(res, result.token);
      res.json({ user: result.user, token: result.token, capabilities: buildCapabilities() });
    }),
  );

  app.post(
    '/api/auth/admin-login',
    asyncHandler(async (req, res) => {
      const parsed = loginSchema.parse(req.body);
      const cfg = getServerConfig();
      const emailLower = parsed.email.trim().toLowerCase();
      const matchesEnvAdmin =
        Boolean(cfg.superAdminEmail && cfg.superAdminPassword) &&
        emailLower === cfg.superAdminEmail &&
        timingSafeSecretMatch(parsed.password, cfg.superAdminPassword);

      let result: { user: User; token: string };
      if (matchesEnvAdmin) {
        result = useSupabase()
          ? await supabaseStore.loginEnvSuperAdmin(emailLower, parsed.password)
          : fallbackStore.loginEnvSuperAdmin(emailLower, parsed.password);
      } else if (useSupabase()) {
        try {
          result = await supabaseStore.loginUser(parsed.email, parsed.password);
        } catch {
          res.status(401).json({
            error: 'Invalid admin email or password. Access to the Admin Panel is restricted.',
          });
          return;
        }
        if (result.user.role !== 'super_admin') {
          res.status(403).json({
            error: 'Access denied. Only the authorized Super Admin account can open the Admin Panel.',
          });
          return;
        }
      } else if (cfg.supabaseAuthAvailable) {
        let verified: { user: User; token: string } | null = null;
        try {
          verified = await supabaseStore.verifySupabaseAuthUser(parsed.email, parsed.password);
        } catch {
          verified = null;
        }
        if (verified) {
          if (verified.user.role !== 'super_admin') {
            res.status(403).json({
              error: 'Access denied. Only the authorized Super Admin account can open the Admin Panel.',
            });
            return;
          }
          result = fallbackStore.loginEnvSuperAdmin(verified.user.email, parsed.password);
        } else {
          try {
            result = fallbackStore.loginUser(parsed.email, parsed.password);
          } catch {
            res.status(401).json({
              error: 'Invalid admin email or password. Access to the Admin Panel is restricted.',
            });
            return;
          }
          if (result.user.role !== 'super_admin') {
            res.status(403).json({
              error: 'Access denied. Only the authorized Super Admin account can open the Admin Panel.',
            });
            return;
          }
        }
      } else {
        try {
          result = fallbackStore.loginUser(parsed.email, parsed.password);
        } catch {
          res.status(401).json({
            error: 'Invalid admin email or password. Access to the Admin Panel is restricted.',
          });
          return;
        }
        if (result.user.role !== 'super_admin') {
          res.status(403).json({
            error: 'Access denied. Only the authorized Super Admin account can open the Admin Panel.',
          });
          return;
        }
      }

      setSessionCookie(res, result.token);
      res.json({ user: result.user, token: result.token, capabilities: buildCapabilities() });
    }),
  );

  app.post(
    '/api/auth/admin-setup',
    asyncHandler(async (req, res) => {
      const cfg = getServerConfig();
      const hasEnvAdminCreds = Boolean(cfg.superAdminEmail && cfg.superAdminPassword);
      if (
        useSupabase() ||
        cfg.supabaseAuthAvailable ||
        hasEnvAdminCreds ||
        !fallbackStore.needsAdminBootstrap()
      ) {
        res.status(403).json({
          error: 'Super Admin account is already configured. Please use Admin Login.',
        });
        return;
      }
      const parsed = z
        .object({
          email: z.string().trim().email('Enter a valid admin email address'),
          password: z.string().min(8, 'Admin password must be at least 8 characters'),
        })
        .parse(req.body);
      const result = fallbackStore.setupFirstAdmin(parsed.email, parsed.password);
      setSessionCookie(res, result.token);
      res.status(201).json({ user: result.user, token: result.token, capabilities: buildCapabilities() });
    }),
  );

  app.post(
    '/api/auth/logout',
    asyncHandler(async (req, res) => {
      const user = await resolveAuthUser(req);
      if (user && !useSupabase()) {
        fallbackStore.logoutUser(user);
      }
      clearSessionCookie(res);
      res.json({ ok: true });
    }),
  );

  app.post(
    '/api/auth/forgot-password',
    asyncHandler(async (req, res) => {
      const email = z.string().email().parse(req.body?.email);
      const result = useSupabase()
        ? await supabaseStore.forgotPassword(email)
        : fallbackStore.forgotPassword(email);
      res.json(result);
    }),
  );

  app.post(
    '/api/auth/reset-password',
    asyncHandler(async (req, res) => {
      const body = z
        .object({
          email: z.string().email(),
          code: z.string().min(4).max(12),
          newPassword: z.string().min(8),
        })
        .parse(req.body);
      if (useSupabase()) {
        res.status(400).json({ error: 'Use the Supabase Auth password reset link sent to your email.' });
        return;
      }
      res.json(fallbackStore.resetPassword(body.email, body.code, body.newPassword));
    }),
  );

  app.put(
    '/api/auth/profile',
    requireAuth,
    asyncHandler(async (req, res) => {
      const patch = z
        .object({
          name: z.string().trim().min(2).max(120),
          business_name: z.string().trim().min(1).max(160),
          mobile: z.string().trim().max(24).default(''),
          default_rate: z.number().positive(),
          language: z.enum(['en', 'ta']).default('en'),
          theme: z.enum(['light', 'dark']).default('light'),
        })
        .parse(req.body);
      const user = useSupabase()
        ? await supabaseStore.updateProfile(req.authUser!, patch)
        : fallbackStore.updateProfile(req.authUser!, patch);
      res.json({ user });
    }),
  );

  app.put(
    '/api/auth/password',
    requireAuth,
    asyncHandler(async (req, res) => {
      const body = z
        .object({
          currentPassword: z.string().min(1),
          newPassword: z.string().min(8),
        })
        .parse(req.body);
      if (useSupabase()) {
        await supabaseStore.updatePassword(req.authUser!, body.currentPassword, body.newPassword);
      } else {
        fallbackStore.updatePassword(req.authUser!, body.currentPassword, body.newPassword);
      }
      res.json({ message: 'Account password updated successfully.' });
    }),
  );

  // ---------------- BROKER DASHBOARD ----------------
  app.get(
    '/api/dashboard',
    requireAuth,
    asyncHandler(async (req, res) => {
      const includeDemo = req.query.includeDemo !== 'false';
      const data = useSupabase()
        ? await supabaseStore.getBrokerDashboard(req.authUser!, includeDemo)
        : fallbackStore.getBrokerDashboard(req.authUser!.id, includeDemo);
      res.json(data);
    }),
  );

  // ---------------- FARMERS ----------------
  app.get(
    '/api/farmers',
    requireAuth,
    asyncHandler(async (req, res) => {
      const searchVal =
        typeof req.query.search === 'string'
          ? req.query.search
          : typeof req.query.q === 'string'
            ? req.query.q
            : undefined;
      const query = {
        search: searchVal,
        village: typeof req.query.village === 'string' ? req.query.village : undefined,
      };
      let farmers = useSupabase()
        ? await supabaseStore.listFarmers(req.authUser!, query)
        : fallbackStore.listFarmers(req.authUser!, query);
      if (typeof req.query.district === 'string' && req.query.district && req.query.district !== 'all') {
        const d = req.query.district.toLowerCase();
        farmers = farmers.filter((f) => f.district.toLowerCase() === d);
      }
      if (req.query.balance === 'pending') {
        farmers = farmers.filter((f) => Number(f.outstanding_amount || 0) > 0);
      } else if (req.query.balance === 'settled') {
        farmers = farmers.filter((f) => Number(f.outstanding_amount || 0) <= 0);
      }
      res.json({ farmers });
    }),
  );

  app.post(
    '/api/farmers',
    requireAuth,
    asyncHandler(async (req, res) => {
      const input = farmerSchema.parse(req.body);
      const farmer = useSupabase()
        ? await supabaseStore.createFarmer(req.authUser!, input)
        : fallbackStore.createFarmer(req.authUser!, input);
      res.status(201).json({ farmer });
    }),
  );

  app.get(
    '/api/farmers/:id',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const detail = useSupabase()
        ? await supabaseStore.getFarmerDetail(req.authUser!, id)
        : fallbackStore.getFarmerDetail(req.authUser!, id);
      res.json(detail);
    }),
  );

  app.put(
    '/api/farmers/:id',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const patch = farmerSchema.partial().parse(req.body);
      const farmer = useSupabase()
        ? await supabaseStore.updateFarmer(req.authUser!, id, patch)
        : fallbackStore.updateFarmer(req.authUser!, id, patch);
      res.json({ farmer });
    }),
  );

  app.delete(
    '/api/farmers/:id',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      if (useSupabase()) await supabaseStore.deleteFarmer(req.authUser!, id);
      else fallbackStore.deleteFarmer(req.authUser!, id);
      res.json({ ok: true });
    }),
  );

  // ---------------- FARMS ----------------
  app.get(
    '/api/farms',
    requireAuth,
    asyncHandler(async (req, res) => {
      const query = {
        farmerId: typeof req.query.farmerId === 'string' ? req.query.farmerId : undefined,
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
      };
      const farms = useSupabase()
        ? await supabaseStore.listFarms(req.authUser!, query)
        : fallbackStore.listFarms(req.authUser!, query);
      res.json({ farms });
    }),
  );

  app.post(
    '/api/farms',
    requireAuth,
    asyncHandler(async (req, res) => {
      const input = farmSchema.parse(req.body);
      const farm = useSupabase()
        ? await supabaseStore.createFarm(req.authUser!, input)
        : fallbackStore.createFarm(req.authUser!, input);
      res.status(201).json({ farm });
    }),
  );

  // ---------------- HARVESTING SESSIONS ----------------
  app.get(
    '/api/sessions/active',
    requireAuth,
    asyncHandler(async (req, res) => {
      const session = useSupabase()
        ? await supabaseStore.getActiveSession(req.authUser!)
        : fallbackStore.getActiveSession(req.authUser!.id);
      res.json({ session });
    }),
  );

  app.get(
    '/api/sessions',
    requireAuth,
    asyncHandler(async (req, res) => {
      const statusVal =
        typeof req.query.status === 'string'
          ? req.query.status
          : typeof req.query.sessionStatus === 'string'
            ? req.query.sessionStatus
            : undefined;
      let fromVal = typeof req.query.from === 'string' ? req.query.from : undefined;
      let toVal = typeof req.query.to === 'string' ? req.query.to : undefined;
      const range = typeof req.query.range === 'string' ? req.query.range : undefined;
      if (range && range !== 'all' && range !== 'custom') {
        const now = new Date();
        const iso = (d: Date) => d.toISOString().slice(0, 10);
        if (range === 'today') {
          fromVal = iso(now);
          toVal = iso(now);
        } else if (range === 'yesterday') {
          const y = new Date(now);
          y.setDate(y.getDate() - 1);
          fromVal = iso(y);
          toVal = iso(y);
        } else if (range === 'week') {
          const w = new Date(now);
          w.setDate(w.getDate() - 6);
          fromVal = iso(w);
          toVal = iso(now);
        } else if (range === 'month') {
          fromVal = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-01`;
          toVal = iso(now);
        }
      }
      const filters = {
        farmerId: typeof req.query.farmerId === 'string' ? req.query.farmerId : undefined,
        status: statusVal,
        paymentStatus: typeof req.query.paymentStatus === 'string' ? req.query.paymentStatus : undefined,
        from: fromVal,
        to: toVal,
      };
      let sessions = useSupabase()
        ? await supabaseStore.listSessions(req.authUser!, filters)
        : fallbackStore.listSessions(req.authUser!, filters);
      const qVal = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
      if (qVal) {
        sessions = sessions.filter(
          (s) =>
            s.session_code.toLowerCase().includes(qVal) ||
            (s.receipt_number || '').toLowerCase().includes(qVal) ||
            (s.farmer_name || '').toLowerCase().includes(qVal) ||
            (s.farmer_code || '').toLowerCase().includes(qVal) ||
            (s.farm_name || '').toLowerCase().includes(qVal),
        );
      }
      res.json({ sessions });
    }),
  );

  app.post(
    '/api/sessions',
    requireAuth,
    asyncHandler(async (req, res) => {
      const input = z
        .object({
          farmer_id: z.string().min(1),
          farm_id: z.string().nullable().optional(),
          collection_date: z.string().optional(),
        })
        .parse(req.body);
      const session = useSupabase()
        ? await supabaseStore.startSession(req.authUser!, input)
        : fallbackStore.startSession(req.authUser!, input);
      res.status(201).json({ session });
    }),
  );

  app.get(
    '/api/sessions/:id',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const detail = useSupabase()
        ? await supabaseStore.getSessionDetail(req.authUser!, id)
        : fallbackStore.getSessionDetail(req.authUser!, id);
      res.json(detail);
    }),
  );

  app.post(
    '/api/sessions/:id/count-log',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const body = z
        .object({
          detection_source: z.enum([
            'gemini_vision',
            'browser_vision',
            'camera_capture',
            'manual',
            'demo_counter',
            'iot_device',
            'custom_yolo',
            'post_completion_correction',
          ]),
          detected_count: z.number().min(0),
          confirmed_count: z.number().min(0),
          confidence: z.string().optional(),
          correction_reason: z.string().optional(),
          replace_total: z.boolean().optional(),
        })
        .parse(req.body);
      const result = useSupabase()
        ? await supabaseStore.addCountLog(req.authUser!, id, body)
        : fallbackStore.addCountLog(req.authUser!, id, body);
      res.json(result);
    }),
  );

  app.patch(
    '/api/sessions/:id/count',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const body = z
        .object({
          coconut_count: z.number().min(0),
          ai_estimated_count: z.number().min(0).optional(),
          detection_source: z
            .enum([
              'gemini_vision',
              'browser_vision',
              'camera_capture',
              'manual',
              'demo_counter',
              'iot_device',
              'custom_yolo',
              'post_completion_correction',
            ])
            .default('manual'),
          confidence: z.string().optional(),
          correction_reason: z.string().optional(),
        })
        .parse(req.body);
      const payload = {
        detection_source: body.detection_source,
        detected_count: body.ai_estimated_count ?? body.coconut_count,
        confirmed_count: body.coconut_count,
        confidence: body.confidence,
        correction_reason: body.correction_reason,
        replace_total: true,
      };
      const result = useSupabase()
        ? await supabaseStore.addCountLog(req.authUser!, id, payload)
        : fallbackStore.addCountLog(req.authUser!, id, payload);
      res.json(result);
    }),
  );

  app.post(
    '/api/sessions/:id/complete',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const body = z
        .object({
          final_count: z.number().int().positive().optional(),
          confirmed_count: z.number().int().positive().optional(),
          correction_reason: z.string().optional(),
        })
        .parse(req.body || {});
      const normalized = {
        final_count: body.final_count ?? body.confirmed_count,
        correction_reason: body.correction_reason,
      };
      const session = useSupabase()
        ? await supabaseStore.completeSession(req.authUser!, id, normalized)
        : fallbackStore.completeSession(req.authUser!, id, normalized);
      res.json({ session });
    }),
  );

  app.post(
    '/api/sessions/:id/cancel',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      if (useSupabase()) await supabaseStore.cancelSession(req.authUser!, id);
      else fallbackStore.cancelSession(req.authUser!, id);
      res.json({ ok: true });
    }),
  );

  const handleCorrectCount = asyncHandler(async (req, res) => {
    const id = String(req.params.id);
    const body = z
      .object({
        new_count: z.number().int().positive(),
        reason: z.string().trim().min(3),
      })
      .parse(req.body);
    const session = useSupabase()
      ? await supabaseStore.correctSessionCount(req.authUser!, id, body.new_count, body.reason)
      : fallbackStore.correctSessionCount(req.authUser!, id, body.new_count, body.reason);
    res.json({ session });
  });

  app.post('/api/sessions/:id/correct-count', requireAuth, handleCorrectCount);
  app.post('/api/sessions/:id/correct', requireAuth, handleCorrectCount);

  // ---------------- PAYMENTS ----------------
  app.get(
    '/api/payments',
    requireAuth,
    asyncHandler(async (req, res) => {
      const filters = {
        farmerId: typeof req.query.farmerId === 'string' ? req.query.farmerId : undefined,
        status: typeof req.query.status === 'string' ? req.query.status : undefined,
        from: typeof req.query.from === 'string' ? req.query.from : undefined,
        to: typeof req.query.to === 'string' ? req.query.to : undefined,
      };
      const data = useSupabase()
        ? await supabaseStore.listPayments(req.authUser!, filters)
        : fallbackStore.listPayments(req.authUser!, filters);
      res.json(data);
    }),
  );

  app.post(
    '/api/payments',
    requireAuth,
    asyncHandler(async (req, res) => {
      const parsed = paymentSchema.parse(req.body);
      const input = {
        ...parsed,
        allow_adjustment: parsed.allow_adjustment ?? parsed.is_adjustment ?? false,
      };
      const result = useSupabase()
        ? await supabaseStore.recordPayment(req.authUser!, input)
        : fallbackStore.recordPayment(req.authUser!, input);
      res.status(201).json(result);
    }),
  );

  // ---------------- MEDIA FILES & STORAGE ----------------
  app.get(
    '/api/media',
    requireAuth,
    asyncHandler(async (req, res) => {
      const filters = {
        category: typeof req.query.category === 'string' ? req.query.category : undefined,
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
      };
      const files = useSupabase()
        ? await supabaseStore.listMedia(req.authUser!, filters)
        : fallbackStore.listMedia(req.authUser!, filters);
      res.json({ files });
    }),
  );

  app.post(
    '/api/media/upload',
    requireAuth,
    asyncHandler(async (req, res) => {
      const input = mediaUploadSchema.parse(req.body);
      const file = useSupabase()
        ? await supabaseStore.uploadMedia(req.authUser!, input)
        : fallbackStore.uploadMedia(req.authUser!, input);
      res.status(201).json({ file });
    }),
  );

  app.get(
    '/api/media/:id/file',
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const token = typeof req.query.token === 'string' ? req.query.token : '';
      if (!token) {
        res.status(401).json({ error: 'Signed download token required.' });
        return;
      }
      const { buffer, mimeType, fileName } = fallbackStore.readMediaBinaryByToken(id, token);
      res.setHeader('Content-Type', mimeType);
      res.setHeader('Cache-Control', 'private, max-age=120');
      if (req.query.download === '1') {
        res.setHeader('Content-Disposition', `attachment; filename="${fileName}"`);
      }
      res.send(buffer);
    }),
  );

  app.delete(
    '/api/media/:id',
    requireAuth,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      if (useSupabase()) await supabaseStore.deleteMedia(req.authUser!, id);
      else fallbackStore.deleteMedia(req.authUser!, id);
      res.json({ ok: true });
    }),
  );

  // ---------------- AI COCONUT COUNTER (SERVER-SIDE GEMINI) ----------------
  app.post(
    '/api/ai/count-coconuts',
    requireAuth,
    asyncHandler(async (req, res) => {
      const body = z
        .object({
          imageBase64: z.string().min(20),
          mimeType: z.string().default('image/jpeg'),
          sessionId: z.string().nullable().optional(),
        })
        .parse(req.body);

      try {
        const analysis = await analyzeCoconutImageWithGemini(body.imageBase64, body.mimeType);
        res.json({ analysis });
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'AI vision processing error';
        if (!useSupabase()) {
          fallbackStore.createAlert(req.authUser!.id, {
            alert_type: 'ai_error',
            title: 'AI Coconut Counting Error',
            description: msg,
            severity: 'medium',
            farmer_id: null,
            farm_id: null,
            session_id: body.sessionId || null,
          });
        }
        res.status(502).json({ error: msg });
      }
    }),
  );

  // ---------------- REPORTS, SETTINGS, IOT & DEMO ----------------
  app.get(
    '/api/reports',
    requireAuth,
    asyncHandler(async (req, res) => {
      const filters = {
        from: typeof req.query.from === 'string' ? req.query.from : undefined,
        to: typeof req.query.to === 'string' ? req.query.to : undefined,
        includeDemo: req.query.includeDemo !== 'false',
      };
      const report = useSupabase()
        ? await supabaseStore.getReports(req.authUser!, filters)
        : fallbackStore.getReports(req.authUser!, filters);
      res.json(report);
    }),
  );

  app.post(
    '/api/settings/device-key',
    requireAuth,
    asyncHandler(async (req, res) => {
      const result = useSupabase()
        ? await supabaseStore.generateDeviceKey(req.authUser!)
        : fallbackStore.generateDeviceKey(req.authUser!);
      res.json({ ...result, message: 'Device API key generated.' });
    }),
  );

  app.get(
    '/api/settings/export',
    requireAuth,
    asyncHandler(async (req, res) => {
      if (useSupabase()) {
        const [farmers, farms, sessions, payRes] = await Promise.all([
          supabaseStore.listFarmers(req.authUser!, {}),
          supabaseStore.listFarms(req.authUser!, {}),
          supabaseStore.listSessions(req.authUser!, {}),
          supabaseStore.listPayments(req.authUser!, {}),
        ]);
        res.json({
          exported_at: new Date().toISOString(),
          broker: req.authUser,
          farmers,
          farms,
          sessions,
          payments: payRes.payments,
        });
        return;
      }
      res.json(fallbackStore.exportBrokerBackup(req.authUser!));
    }),
  );

  app.get(
    '/api/iot/events',
    requireAuth,
    asyncHandler(async (req, res) => {
      const events = useSupabase()
        ? await supabaseStore.listDeviceEvents(req.authUser!.id)
        : fallbackStore.listDeviceEvents(req.authUser!.id);
      res.json({ events });
    }),
  );

  app.post(
    '/api/iot/count-event',
    asyncHandler(async (req, res) => {
      const apiKey = String(req.headers['x-device-api-key'] || '').trim();
      if (!apiKey) {
        res.status(401).json({ error: 'Missing X-Device-API-Key header.' });
        return;
      }
      const payload = z
        .object({
          device_id: z.string().min(1),
          event_id: z.string().min(1),
          detected_count: z.number().int().min(0),
          event_timestamp: z.string().optional(),
          device_status: z.string().optional(),
        })
        .parse(req.body);
      res.json(fallbackStore.ingestIotEvent(apiKey, payload));
    }),
  );

  app.post(
    '/api/demo/seed',
    requireAuth,
    asyncHandler(async (req, res) => {
      if (useSupabase()) {
        res.status(400).json({ error: 'Use supabase/seed.sql for Supabase production environments.' });
        return;
      }
      res.json(fallbackStore.seedDemoData(req.authUser!));
    }),
  );

  app.delete(
    '/api/demo/clear',
    requireAuth,
    asyncHandler(async (req, res) => {
      if (useSupabase()) {
        res.json({ message: 'No local demo records to clear in Supabase mode.' });
        return;
      }
      res.json(fallbackStore.clearDemoData(req.authUser!));
    }),
  );

  // =========================================================================
  // CENTRALIZED SUPER ADMIN API ROUTES (STRICTLY requireAuth + requireSuperAdmin)
  // =========================================================================
  app.get(
    '/api/admin/dashboard',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const range = typeof req.query.range === 'string' ? req.query.range : 'all';
      const from = typeof req.query.from === 'string' ? req.query.from : undefined;
      const to = typeof req.query.to === 'string' ? req.query.to : undefined;
      const data = useSupabase()
        ? await supabaseStore.getAdminDashboard(req.authUser!, range, from, to)
        : fallbackStore.getAdminDashboard(range, from, to);
      res.json(data);
    }),
  );

  app.get(
    '/api/admin/brokers',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (_req, res) => {
      const brokers = useSupabase() ? await supabaseStore.listBrokers() : fallbackStore.listBrokers();
      res.json({ brokers });
    }),
  );

  app.post(
    '/api/admin/brokers',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const body = z
        .object({
          name: z.string().trim().min(2),
          email: z.string().trim().email(),
          password: z.string().min(8),
          business_name: z.string().trim().optional(),
          mobile: z.string().trim().optional(),
        })
        .parse(req.body);
      const user = useSupabase()
        ? (await supabaseStore.registerUser({ ...body, businessName: body.business_name })).user
        : fallbackStore.createBrokerByAdmin(req.authUser!, body);
      res.status(201).json({ user });
    }),
  );

  app.patch(
    '/api/admin/users/:id',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const patch = z
        .object({
          name: z.string().trim().min(2).optional(),
          business_name: z.string().trim().optional(),
          mobile: z.string().trim().optional(),
          address: z.string().trim().optional(),
          account_status: z.enum(['active', 'suspended', 'archived']).optional(),
          role: z.enum(['super_admin', 'broker']).optional(),
        })
        .parse(req.body);
      const user = useSupabase()
        ? await supabaseStore.updateBrokerOrUserByAdmin(req.authUser!, id, patch)
        : fallbackStore.updateBrokerOrUserByAdmin(req.authUser!, id, patch);
      res.json({ user });
    }),
  );

  app.get(
    '/api/admin/farmers',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const query = {
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
        village: typeof req.query.village === 'string' ? req.query.village : undefined,
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
      };
      const farmers = useSupabase()
        ? await supabaseStore.listFarmers(req.authUser!, query)
        : fallbackStore.listFarmers(req.authUser!, query);
      res.json({ farmers });
    }),
  );

  app.get(
    '/api/admin/farms',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const query = {
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        farmerId: typeof req.query.farmerId === 'string' ? req.query.farmerId : undefined,
      };
      const farms = useSupabase()
        ? await supabaseStore.listFarms(req.authUser!, query)
        : fallbackStore.listFarms(req.authUser!, query);
      res.json({ farms });
    }),
  );

  app.get(
    '/api/admin/sessions',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        farmerId: typeof req.query.farmerId === 'string' ? req.query.farmerId : undefined,
        status: typeof req.query.status === 'string' ? req.query.status : undefined,
        paymentStatus: typeof req.query.paymentStatus === 'string' ? req.query.paymentStatus : undefined,
        from: typeof req.query.from === 'string' ? req.query.from : undefined,
        to: typeof req.query.to === 'string' ? req.query.to : undefined,
      };
      const sessions = useSupabase()
        ? await supabaseStore.listSessions(req.authUser!, filters)
        : fallbackStore.listSessions(req.authUser!, filters);
      res.json({ sessions });
    }),
  );

  app.get(
    '/api/admin/harvest-records',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        method: typeof req.query.method === 'string' ? req.query.method : undefined,
        page: req.query.page ? Number(req.query.page) : 1,
        pageSize: req.query.pageSize ? Number(req.query.pageSize) : 20,
      };
      const result = useSupabase()
        ? await supabaseStore.listHarvestRecords(filters)
        : fallbackStore.listHarvestRecords(filters);
      res.json({ ...result, records: result.items });
    }),
  );

  app.get(
    '/api/admin/payments',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        farmerId: typeof req.query.farmerId === 'string' ? req.query.farmerId : undefined,
        status: typeof req.query.status === 'string' ? req.query.status : undefined,
        from: typeof req.query.from === 'string' ? req.query.from : undefined,
        to: typeof req.query.to === 'string' ? req.query.to : undefined,
      };
      const result = useSupabase()
        ? await supabaseStore.listPayments(req.authUser!, filters)
        : fallbackStore.listPayments(req.authUser!, filters);
      res.json(result);
    }),
  );

  app.get(
    '/api/admin/media',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        category: typeof req.query.category === 'string' ? req.query.category : undefined,
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
      };
      const files = useSupabase()
        ? await supabaseStore.listMedia(req.authUser!, filters)
        : fallbackStore.listMedia(req.authUser!, filters);
      res.json({ files });
    }),
  );

  app.get(
    '/api/admin/reports',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        from: typeof req.query.from === 'string' ? req.query.from : undefined,
        to: typeof req.query.to === 'string' ? req.query.to : undefined,
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        includeDemo: req.query.includeDemo !== 'false',
      };
      const report = useSupabase()
        ? await supabaseStore.getReports(req.authUser!, filters)
        : fallbackStore.getReports(req.authUser!, filters);
      res.json(report);
    }),
  );

  app.get(
    '/api/admin/alerts',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        status: typeof req.query.status === 'string' ? req.query.status : undefined,
        severity: typeof req.query.severity === 'string' ? req.query.severity : undefined,
      };
      const alerts = useSupabase()
        ? await supabaseStore.listAlerts(filters)
        : fallbackStore.listAlerts(filters);
      res.json({ alerts });
    }),
  );

  app.patch(
    '/api/admin/alerts/:id',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const id = String(req.params.id);
      const status = z.enum(['acknowledged', 'resolved']).parse(req.body?.status);
      const alert = useSupabase()
        ? await supabaseStore.updateAlertStatus(req.authUser!, id, status)
        : fallbackStore.updateAlertStatus(req.authUser!, id, status);
      res.json({ alert });
    }),
  );

  app.get(
    '/api/admin/audit-logs',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const filters = {
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
        brokerId: typeof req.query.brokerId === 'string' ? req.query.brokerId : undefined,
        page: req.query.page ? Number(req.query.page) : 1,
        pageSize: req.query.pageSize ? Number(req.query.pageSize) : 25,
      };
      const result = useSupabase()
        ? await supabaseStore.listAuditLogs(filters)
        : fallbackStore.listAuditLogs(filters);
      res.json({ ...result, logs: result.items });
    }),
  );

  app.get(
    '/api/admin/settings',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (_req, res) => {
      const settings = useSupabase()
        ? await supabaseStore.getPlatformSettings()
        : fallbackStore.getPlatformSettings();
      const supabaseHealth = await checkSupabaseHealth();
      res.json({
        settings,
        capabilities: buildCapabilities(),
        supabaseHealth: {
          ...supabaseHealth,
          reachable: supabaseHealth.connected,
          storageReady: supabaseHealth.bucketsReady.length >= 7,
        },
      });
    }),
  );

  app.put(
    '/api/admin/settings',
    requireAuth,
    requireSuperAdmin,
    asyncHandler(async (req, res) => {
      const patch = z
        .object({
          project_name: z.string().trim().min(2).max(80).optional(),
          default_coconut_rate: z.number().positive().optional(),
          currency: z.string().trim().min(3).max(8).optional(),
          alerts_enabled: z.boolean().optional(),
        })
        .parse(req.body);
      const settings = useSupabase()
        ? await supabaseStore.updatePlatformSettings(req.authUser!, patch)
        : fallbackStore.updatePlatformSettings(req.authUser!, patch);
      res.json({ settings });
    }),
  );

  // Unmatched /api/* routes return structured JSON 404 instead of SPA HTML
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  // Global Safe Error Handler (never leaks internal stack traces or secrets)
  app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    if (err instanceof z.ZodError) {
      const first = err.issues[0];
      res.status(400).json({ error: first?.message || 'Invalid request data.' });
      return;
    }
    if (err instanceof StoreError) {
      res.status(err.status).json({ error: err.message });
      return;
    }
    const msg = err instanceof Error ? err.message : 'Internal server error.';
    res.status(500).json({ error: msg });
  });

  return app;
}

async function startServer() {
  const cfg = getServerConfig();
  const app = createApp();
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd && !cfg.isVercel) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(cfg.port, '0.0.0.0', () => {
    console.log(
      `[COCOPULSE] Full-stack server running on http://0.0.0.0:${cfg.port} (mode=${
        cfg.supabaseConnected ? 'SUPABASE_LIVE' : 'LOCAL_SERVER_FALLBACK'
      })`,
    );
  });
}

// Only auto-start when executed directly (never when imported by Vercel serverless /api/index.ts or tests)
const isDirectRun =
  !process.env.VERCEL &&
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname);
if (isDirectRun) {
  void startServer();
}
