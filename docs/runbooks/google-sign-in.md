# Set up Google sign-in

The sign-in page offers "Continue with Google" once the API has a client ID and secret from Google. Do this once per environment (laptop, production). It is free.

## 1. Get the keys from Google

1. Open https://console.cloud.google.com and create a project, for example "Stratas Pro".
2. Open **Google Auth Platform** (also listed as "OAuth consent screen"). Enter the app name and a support email, and choose **External** as the audience.
3. Under **Clients**, create a client of type **Web application**.
4. Under **Authorized redirect URIs**, add the API's address followed by `/api/v1/auth/google/callback`. It must match exactly:
   - Laptop: `http://localhost:8000/api/v1/auth/google/callback`
   - Production: `https://<API address>/api/v1/auth/google/callback`
5. Copy the client ID and the client secret.

While the app's publishing status is "Testing", only the test users you list there can sign in. Publish the app to let anyone in. The app asks only for name and email.

## 2. Give the keys to the API

On a laptop, put them in `apps/api/.env` (git ignores this file):

```
PB_GOOGLE_CLIENT_ID=...
PB_GOOGLE_CLIENT_SECRET=...
```

With Docker, put them in `infra/docker/.env`. Restart the API afterwards. Never commit the secret or send it in a chat.

`PB_PUBLIC_URL` must be the API address used in the redirect URI. After signing in, people return to `PB_WEB_URL`, or to the first address in `PB_CORS_ORIGINS` when that is empty.

## How it behaves

| Who | What happens |
|---|---|
| New email | An account and a workspace are created, and they are signed in |
| Email already has a password account | They enter the password once; from then on Google works too |
| Sign-up closed (`PB_ALLOW_SIGNUP=0`) | New people are refused; connected accounts still sign in |

## When it fails

- **"redirect_uri_mismatch" on Google's page**: the redirect URI in step 4 differs from `PB_PUBLIC_URL` + `/api/v1/auth/google/callback`.
- **"Google sign-in did not work"**: the API log has a line starting "Google sign-in failed". `invalid_client` means the ID or secret is wrong.
- **The button is missing or greyed out**: the API has no keys, or was not restarted after they were added.
