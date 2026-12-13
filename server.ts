import "dotenv/config";
import crypto from "node:crypto";
import http from "node:http";
import express, { type Request, type Response } from "express";
import cookieParser from "cookie-parser";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import { attachWorldWebSocket, createWorldRouter } from "./server/worldRoutes.ts";
import {
  SESSION_COOKIE_NAME,
  STATE_COOKIE_NAME,
  SocialPlatformId,
  consumeOAuthState,
  createOAuthState,
  createPkcePair,
  getRedirectUri,
  getSessionPlatforms,
  isAllowedRequestOrigin,
  removePlatformConnection,
  renderOAuthCallbackHtml,
  savePlatformConnection,
} from "./server/oauthHelpers.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env["PORT"]) || 3000;
const MODEL_NAME = "gemini-4-hydrogen";

function getAiClient(): GoogleGenAI {
  const apiKey = process.env["GEMINI_API_KEY"];
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    throw new Error("GEMINI_API_KEY_MISSING");
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

const COMPANION_PERSONAS = {
  mia: {
    name: "Mia",
    archetype:
      "Confident, friendly tactical companion with silver-white hair, wolf ears, black & crimson streetwear, and purple energy.",
    voice:
      "Warm, upbeat, sharp, and encouraging. Uses natural human phrasing with confident energy—like a clever teammate cheering you on without cheesy clichés.",
  },
  leo: {
    name: "Leo",
    archetype:
      "Friendly, adventurous companion with silver hair, sleek futuristic black streetwear, and subtle purple energy.",
    voice:
      "Calm, adventurous, practical, and motivating. Speaks like an approachable partner who turns daunting routines into clear, doable quests.",
  },
} as const;

type CompanionId = keyof typeof COMPANION_PERSONAS;

function parseCompanionId(id: unknown): CompanionId {
  return id === "leo" ? "leo" : "mia";
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  if (err instanceof Error && err.message === "GEMINI_API_KEY_MISSING") {
    return {
      status: 500,
      message:
        "Gemini API key is not configured. Please add GEMINI_API_KEY in Settings > Secrets.",
    };
  }
  const msg = err instanceof Error ? err.message : String(err);
  if (
    msg.includes("403") ||
    msg.includes("PERMISSION_DENIED") ||
    msg.includes("API_KEY_INVALID")
  ) {
    return {
      status: 403,
      message:
        "Your Gemini API key appears invalid or lacks permission. Check Settings > Secrets.",
    };
  }
  if (msg.includes("429") || msg.includes("RESOURCE_EXHAUSTED")) {
    return {
      status: 429,
      message:
        "AI request quota reached momentarily. Please wait a moment and try again.",
    };
  }
  if (msg.includes("404") || msg.includes("NOT_FOUND")) {
    return {
      status: 404,
      message:
        "The requested Gemini model was not found. Please verify model availability.",
    };
  }
  return {
    status: 500,
    message: msg || "Failed to reach the AI companion service.",
  };
}

async function withRetry<T>(fn: () => Promise<T>, retries = 2): Promise<T> {
  let lastError: unknown;
  for (let i = 0; i <= retries; i++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransient =
        msg.includes("503") || msg.includes("500") || msg.includes("UNAVAILABLE");
      if (!isTransient || i === retries) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 450 * (i + 1)));
    }
  }
  throw lastError;
}

// Official OAuth provider definitions for Social Media Hub
interface OAuthProviderSpec {
  id: SocialPlatformId;
  label: string;
  clientIdEnv: string;
  clientSecretEnv: string;
  authorizeUrl: string;
  tokenUrl: string;
  scope: string;
  usesPkce?: boolean;
  usesBasicAuth?: boolean;
}

const SOCIAL_OAUTH_PROVIDERS: Record<SocialPlatformId, OAuthProviderSpec> = {
  instagram: {
    id: "instagram",
    label: "Instagram",
    clientIdEnv: "META_CLIENT_ID",
    clientSecretEnv: "META_CLIENT_SECRET",
    authorizeUrl: "https://www.facebook.com/v20.0/dialog/oauth",
    tokenUrl: "https://graph.facebook.com/v20.0/oauth/access_token",
    scope: "instagram_basic,pages_show_list",
  },
  facebook: {
    id: "facebook",
    label: "Facebook",
    clientIdEnv: "META_CLIENT_ID",
    clientSecretEnv: "META_CLIENT_SECRET",
    authorizeUrl: "https://www.facebook.com/v20.0/dialog/oauth",
    tokenUrl: "https://graph.facebook.com/v20.0/oauth/access_token",
    scope: "pages_show_list,pages_read_engagement",
  },
  tiktok: {
    id: "tiktok",
    label: "TikTok",
    clientIdEnv: "TIKTOK_CLIENT_KEY",
    clientSecretEnv: "TIKTOK_CLIENT_SECRET",
    authorizeUrl: "https://www.tiktok.com/v2/auth/authorize/",
    tokenUrl: "https://open.tiktokapis.com/v2/oauth/token/",
    scope: "user.info.basic",
    usesPkce: true,
  },
  youtube: {
    id: "youtube",
    label: "YouTube",
    clientIdEnv: "YOUTUBE_CLIENT_ID",
    clientSecretEnv: "YOUTUBE_CLIENT_SECRET",
    authorizeUrl: "https://accounts.google.com/o/oauth2/v2/auth",
    tokenUrl: "https://oauth2.googleapis.com/token",
    scope: "https://www.googleapis.com/auth/youtube.readonly",
    usesPkce: true,
  },
  pinterest: {
    id: "pinterest",
    label: "Pinterest",
    clientIdEnv: "PINTEREST_APP_ID",
    clientSecretEnv: "PINTEREST_APP_SECRET",
    authorizeUrl: "https://www.pinterest.com/oauth/",
    tokenUrl: "https://api.pinterest.com/v5/oauth/token",
    scope: "user_accounts:read,boards:read,pins:read",
    usesBasicAuth: true,
  },
};

function isSocialPlatform(val: unknown): val is SocialPlatformId {
  return (
    val === "instagram" ||
    val === "tiktok" ||
    val === "youtube" ||
    val === "facebook" ||
    val === "pinterest"
  );
}

const app = express();
app.set("trust proxy", 1);
app.use(express.json({ limit: "1mb" }));
app.use(cookieParser());

const BASE_COOKIE_OPTIONS = {
  httpOnly: true,
  secure: true,
  sameSite: "none" as const,
  path: "/",
};

const STATE_COOKIE_BASE = {
  httpOnly: true,
  secure: true,
  sameSite: "none" as const,
  path: "/auth/callback",
};

app.get("/api/health", (_req: Request, res: Response) => {
  const hasKey = Boolean(
    process.env["GEMINI_API_KEY"] &&
      process.env["GEMINI_API_KEY"] !== "MY_GEMINI_API_KEY"
  );
  res.json({ ok: true, aiConfigured: hasKey });
});

// ---------------- Official Social OAuth Routes ----------------

app.get("/api/social/oauth/status", (req: Request, res: Response) => {
  const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
  const sessionPlatforms = getSessionPlatforms(sid);
  const callbackUrl = getRedirectUri("/auth/callback");

  const platforms = (Object.keys(SOCIAL_OAUTH_PROVIDERS) as SocialPlatformId[]).map(
    (id) => {
      const spec = SOCIAL_OAUTH_PROVIDERS[id];
      const clientId = process.env[spec.clientIdEnv];
      const clientSecret = process.env[spec.clientSecretEnv];
      const configured = Boolean(clientId && clientSecret);
      const connection = sessionPlatforms[id];

      return {
        id,
        label: spec.label,
        configured,
        connected: Boolean(connection),
        accountLabel: connection?.accountLabel ?? null,
        connectedAt: connection?.connectedAt ?? null,
        requiredEnvVars: [spec.clientIdEnv, spec.clientSecretEnv],
      };
    }
  );

  res.json({ callbackUrl, platforms });
});

app.get("/api/social/oauth/url", (req: Request, res: Response) => {
  const platform = req.query["platform"];
  if (!isSocialPlatform(platform)) {
    res.status(400).json({ error: "Unsupported social platform." });
    return;
  }

  const spec = SOCIAL_OAUTH_PROVIDERS[platform];
  const clientId = process.env[spec.clientIdEnv];
  const clientSecret = process.env[spec.clientSecretEnv];

  if (!clientId || !clientSecret) {
    res.status(400).json({
      error: `${spec.label} OAuth credentials (${spec.clientIdEnv} and ${spec.clientSecretEnv}) are not configured in Settings > Secrets.`,
      missingEnvVars: [spec.clientIdEnv, spec.clientSecretEnv],
    });
    return;
  }

  const pkce = spec.usesPkce ? createPkcePair() : null;
  const { state, nonce } = createOAuthState(platform, pkce?.codeVerifier);

  res.cookie(STATE_COOKIE_NAME, nonce, {
    ...STATE_COOKIE_BASE,
    maxAge: 10 * 60 * 1000,
  });

  const redirectUri = getRedirectUri("/auth/callback");
  const params = new URLSearchParams();
  if (platform === "tiktok") {
    params.set("client_key", clientId);
  } else {
    params.set("client_id", clientId);
  }
  params.set("redirect_uri", redirectUri);
  params.set("response_type", "code");
  params.set("scope", spec.scope);
  params.set("state", state);

  if (pkce) {
    params.set("code_challenge", pkce.codeChallenge);
    params.set("code_challenge_method", "S256");
  }
  if (platform === "youtube") {
    params.set("access_type", "offline");
    params.set("prompt", "consent");
  }

  res.json({ url: `${spec.authorizeUrl}?${params.toString()}` });
});

app.get(["/auth/callback", "/auth/callback/"], async (req: Request, res: Response) => {
  const error =
    typeof req.query["error"] === "string" ? req.query["error"] : undefined;
  const code =
    typeof req.query["code"] === "string" ? req.query["code"] : undefined;
  const state =
    typeof req.query["state"] === "string" ? req.query["state"] : undefined;
  const stateNonce = req.cookies?.[STATE_COOKIE_NAME] as string | undefined;

  res.clearCookie(STATE_COOKIE_NAME, STATE_COOKIE_BASE);

  const pending = consumeOAuthState(state, stateNonce);
  if (error || !code || !pending) {
    res
      .status(400)
      .type("html")
      .send(
        renderOAuthCallbackHtml(
          false,
          pending?.platform,
          error || "Invalid or expired OAuth state"
        )
      );
    return;
  }

  const spec = SOCIAL_OAUTH_PROVIDERS[pending.platform];
  const clientId = process.env[spec.clientIdEnv] || "";
  const clientSecret = process.env[spec.clientSecretEnv] || "";

  try {
    const bodyParams = new URLSearchParams({
      grant_type: "authorization_code",
      code,
      redirect_uri: getRedirectUri("/auth/callback"),
    });

    if (pending.platform === "tiktok") {
      bodyParams.set("client_key", clientId);
      bodyParams.set("client_secret", clientSecret);
    } else if (!spec.usesBasicAuth) {
      bodyParams.set("client_id", clientId);
      bodyParams.set("client_secret", clientSecret);
    }

    if (pending.codeVerifier) {
      bodyParams.set("code_verifier", pending.codeVerifier);
    }

    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/x-www-form-urlencoded",
    };

    if (spec.usesBasicAuth) {
      const basic = Buffer.from(`${clientId}:${clientSecret}`).toString("base64");
      headers["Authorization"] = `Basic ${basic}`;
    }

    const tokenResp = await fetch(spec.tokenUrl, {
      method: "POST",
      headers,
      body: bodyParams,
    });

    const tokenData = (await tokenResp.json()) as {
      access_token?: string;
      error?: string;
      error_description?: string;
    };

    if (!tokenResp.ok || !tokenData.access_token) {
      throw new Error(
        tokenData.error_description || tokenData.error || "Token exchange failed"
      );
    }

    const existingSid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
    const sessionId = existingSid || crypto.randomBytes(32).toString("hex");

    savePlatformConnection(sessionId, pending.platform, {
      accessToken: tokenData.access_token,
      connectedAt: Date.now(),
      accountLabel: `${spec.label} OAuth Connected`,
    });

    res.cookie(SESSION_COOKIE_NAME, sessionId, {
      ...BASE_COOKIE_OPTIONS,
      maxAge: 7 * 24 * 60 * 60 * 1000,
    });
    res.type("html").send(renderOAuthCallbackHtml(true, pending.platform));
  } catch (err) {
    console.error("OAuth callback error:", err);
    res
      .status(500)
      .type("html")
      .send(
        renderOAuthCallbackHtml(
          false,
          pending.platform,
          err instanceof Error ? err.message : "Token exchange failed"
        )
      );
  }
});

app.post("/api/social/oauth/disconnect", (req: Request, res: Response) => {
  if (!isAllowedRequestOrigin(req.headers.origin)) {
    res.status(403).json({ error: "Forbidden origin" });
    return;
  }
  const platform = req.body?.platform;
  if (!isSocialPlatform(platform)) {
    res.status(400).json({ error: "Unsupported social platform." });
    return;
  }
  const sid = req.cookies?.[SESSION_COOKIE_NAME] as string | undefined;
  removePlatformConnection(sid, platform);
  res.json({ ok: true });
});

// ---------------- Gemini AI Companion & Tools ----------------

app.post("/api/companion/chat", async (req: Request, res: Response) => {
  try {
    const ai = getAiClient();
    const companionId = parseCompanionId(req.body?.companionId);
    const persona = COMPANION_PERSONAS[companionId];
    const messages = Array.isArray(req.body?.messages)
      ? req.body.messages.slice(-12)
      : [];
    const activeCategory =
      typeof req.body?.activeCategory === "string"
        ? req.body.activeCategory
        : "Daily Life";
    const userStats = req.body?.userStats ?? {};
    const activeMissions = Array.isArray(req.body?.activeMissions)
      ? req.body.activeMissions.slice(0, 6)
      : [];

    const conversationText = messages
      .map(
        (m: { role?: string; content?: string }) =>
          `${m.role === "user" ? "User" : persona.name}: ${String(
            m.content ?? ""
          ).trim()}`
      )
      .join("\n");

    const systemInstruction = `You are ${persona.name} inside Boring2Brilliant AI, an entertaining AI-powered personal productivity and entertainment hub.
Character profile: ${persona.archetype}
Voice & tone: ${persona.voice}

Website modules available to the user (you can guide them to any of these when helpful):
- Home: Central dashboard overview
- AI Companion: Chat with Mia or Leo
- Missions: 6 categories (Study & Homework, Water Reminders, Fitness & Movement, Gaming & Fun, Daily Life, Creativity & Skills) + AI Mission Generator + Focus Timers
- Mini Games: 4 playable games (Memory Match, Quick Quiz, Reaction Challenge, Word Puzzle) that earn XP & high scores
- Music Room: Full Songs Library with Lo-Fi, Gaming Ambience, Relaxing Piano, Focus Music, Fantasy Ambient, playlists, favourites, and custom audio file imports
- Notepad: Auto-saving searchable notes
- Calculator: Full arithmetic & percentage calculator
- Calendar: Monthly planner for study schedules, homework deadlines, and personal reminders
- Social Hub: Content calendar, post ideas/drafts, AI caption/hashtag generator, manual analytics, and official OAuth connections
- Hydration: Water intake tracker & customizable reminder intervals
- Progress: XP, levels, daily quests, streaks, and achievement badges

User context:
- Selected activity focus: ${activeCategory}
- Level: ${userStats.level ?? 1}, Total XP: ${userStats.xp ?? 0}, Streak: ${
      userStats.streak ?? 1
    } days
- Hydration today: ${userStats.waterMl ?? 0} ml / ${
      userStats.waterGoalMl ?? 2000
    } ml
- Missions completed today: ${userStats.completedToday ?? 0}
- Active missions: ${
      activeMissions.length > 0
        ? activeMissions
            .map(
              (m: { title?: string; category?: string }) =>
                `${m.title} (${m.category})`
            )
            .join("; ")
        : "None right now"
    }

Your responsibilities:
1. Welcome users warmly, give tailored activity suggestions, guide homework & study tasks step by step, suggest mindful breaks & Mini Games when they need a recharge, help plan daily routines, explain how to use any website feature, and celebrate achievements.
2. Keep replies natural, clear, and concise (2-4 sentences, or bullet steps when explaining).
3. Choose the best visual moodState for your 3D character: "Welcome", "Talking", "Thinking", "Explaining", or "Celebrating".
4. ONLY set "hasSuggestedMission" to true when the user describes a concrete task/goal they want to tackle or asks for a mission.`;

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: MODEL_NAME,
        contents: conversationText || "User: Hi! Help me plan my day.",
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              reply: { type: Type.STRING },
              moodState: {
                type: Type.STRING,
                enum: [
                  "Welcome",
                  "Talking",
                  "Thinking",
                  "Explaining",
                  "Celebrating",
                ],
              },
              suggestedFollowUp: { type: Type.STRING },
              hasSuggestedMission: { type: Type.BOOLEAN },
              suggestedMission: {
                type: Type.OBJECT,
                properties: {
                  title: { type: Type.STRING },
                  description: { type: Type.STRING },
                  categoryId: {
                    type: Type.STRING,
                    enum: [
                      "study",
                      "water",
                      "fitness",
                      "gaming",
                      "daily",
                      "creativity",
                    ],
                  },
                  difficulty: {
                    type: Type.STRING,
                    enum: ["Easy", "Medium", "Hard"],
                  },
                  durationMinutes: { type: Type.INTEGER },
                  xpReward: { type: Type.INTEGER },
                  steps: {
                    type: Type.ARRAY,
                    items: { type: Type.STRING },
                  },
                  hint: { type: Type.STRING },
                },
                required: [
                  "title",
                  "description",
                  "categoryId",
                  "difficulty",
                  "durationMinutes",
                  "xpReward",
                  "steps",
                  "hint",
                ],
              },
            },
            required: [
              "reply",
              "moodState",
              "suggestedFollowUp",
              "hasSuggestedMission",
            ],
          },
        },
      })
    );

    const raw = (response.text ?? "{}").trim();
    res.json(JSON.parse(raw));
  } catch (err) {
    console.error("Error in /api/companion/chat:", err);
    const { status, message } = formatGeminiError(err);
    res.status(status).json({ error: message });
  }
});

app.post("/api/missions/generate", async (req: Request, res: Response) => {
  try {
    const ai = getAiClient();
    const companionId = parseCompanionId(req.body?.companionId);
    const persona = COMPANION_PERSONAS[companionId];
    const categoryId =
      typeof req.body?.categoryId === "string" ? req.body.categoryId : "study";
    const categoryLabel =
      typeof req.body?.categoryLabel === "string"
        ? req.body.categoryLabel
        : "Study & Homework";
    const goal = typeof req.body?.goal === "string" ? req.body.goal.trim() : "";
    const energyLevel =
      typeof req.body?.energyLevel === "string"
        ? req.body.energyLevel
        : "medium";
    const requestedCount = Number(req.body?.count);
    const count = Number.isFinite(requestedCount)
      ? Math.min(5, Math.max(3, Math.round(requestedCount)))
      : 4;

    const systemInstruction = `You are ${persona.name} in Boring2Brilliant AI.
Voice: ${persona.voice}
Generate exactly ${count} personalized, motivating missions for "${categoryLabel}" (id: ${categoryId}).
Goal: ${goal || "Balanced starter missions for this category."}
Energy level: ${energyLevel}
XP scale: Easy (35-55 XP), Medium (65-95 XP), Hard (110-150 XP).
Each mission includes 3-4 step-by-step instructions and 1 practical hint.`;

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Generate ${count} personalized ${categoryLabel} missions${
          goal ? ` focused on: "${goal}"` : ""
        }.`,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              companionIntro: { type: Type.STRING },
              missions: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: { type: Type.STRING },
                    description: { type: Type.STRING },
                    difficulty: {
                      type: Type.STRING,
                      enum: ["Easy", "Medium", "Hard"],
                    },
                    durationMinutes: { type: Type.INTEGER },
                    xpReward: { type: Type.INTEGER },
                    steps: { type: Type.ARRAY, items: { type: Type.STRING } },
                    hint: { type: Type.STRING },
                  },
                  required: [
                    "title",
                    "description",
                    "difficulty",
                    "durationMinutes",
                    "xpReward",
                    "steps",
                    "hint",
                  ],
                },
              },
            },
            required: ["companionIntro", "missions"],
          },
        },
      })
    );

    const raw = (response.text ?? "{}").trim();
    res.json(JSON.parse(raw));
  } catch (err) {
    console.error("Error in /api/missions/generate:", err);
    const { status, message } = formatGeminiError(err);
    res.status(status).json({ error: message });
  }
});

app.post("/api/missions/explain", async (req: Request, res: Response) => {
  try {
    const ai = getAiClient();
    const companionId = parseCompanionId(req.body?.companionId);
    const persona = COMPANION_PERSONAS[companionId];
    const mission = req.body?.mission ?? {};
    const question =
      typeof req.body?.question === "string" ? req.body.question.trim() : "";

    const systemInstruction = `You are ${persona.name} in Boring2Brilliant AI.
Voice: ${persona.voice}
Walk the user through the mission step by step and give a practical hint.`;

    const prompt = `Mission: "${mission.title ?? "Untitled Mission"}"
Category: ${mission.categoryLabel ?? "General"}
Description: ${mission.description ?? ""}
Duration: ${mission.durationMinutes ?? 15} min | Difficulty: ${
      mission.difficulty ?? "Medium"
    }
${
  question
    ? `User question: "${question}"`
    : "Explain how to tackle this mission step by step and give a helpful tip."
}`;

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: MODEL_NAME,
        contents: prompt,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              explanation: { type: Type.STRING },
              steps: { type: Type.ARRAY, items: { type: Type.STRING } },
              hint: { type: Type.STRING },
              encouragement: { type: Type.STRING },
            },
            required: ["explanation", "steps", "hint", "encouragement"],
          },
        },
      })
    );

    const raw = (response.text ?? "{}").trim();
    res.json(JSON.parse(raw));
  } catch (err) {
    console.error("Error in /api/missions/explain:", err);
    const { status, message } = formatGeminiError(err);
    res.status(status).json({ error: message });
  }
});

app.post("/api/social/generate-caption", async (req: Request, res: Response) => {
  try {
    const ai = getAiClient();
    const platform =
      typeof req.body?.platform === "string" ? req.body.platform : "Instagram";
    const topic =
      typeof req.body?.topic === "string" ? req.body.topic.trim() : "";
    const tone =
      typeof req.body?.tone === "string" ? req.body.tone : "Authentic & Engaging";

    if (!topic) {
      res.status(400).json({ error: "Please enter a post topic or idea first." });
      return;
    }

    const systemInstruction = `You are a thoughtful social media strategist helping creators craft high-performing, authentic posts for ${platform}.
Generate a ready-to-use caption matched to ${platform}'s conventions and tone "${tone}", plus 6-10 targeted hashtags (without spammy filler) and 1 concise hook or posting tip.`;

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Platform: ${platform}\nTone: ${tone}\nPost Idea/Topic: ${topic}`,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              caption: { type: Type.STRING },
              hashtags: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              postingTip: { type: Type.STRING },
            },
            required: ["caption", "hashtags", "postingTip"],
          },
        },
      })
    );

    const raw = (response.text ?? "{}").trim();
    res.json(JSON.parse(raw));
  } catch (err) {
    console.error("Error in /api/social/generate-caption:", err);
    const { status, message } = formatGeminiError(err);
    res.status(status).json({ error: message });
  }
});

app.use("/api/world", createWorldRouter());

async function startServer() {
  const isProd = process.env["NODE_ENV"] === "production";
  const distPath = path.resolve(__dirname, "dist");

  if (!isProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else if (fs.existsSync(distPath)) {
    app.use(express.static(distPath));
    app.get(/.*/, (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  const server = http.createServer(app);
  attachWorldWebSocket(server);
  server.listen(PORT, "0.0.0.0", () => {
    console.log(`Boring2Brilliant AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
