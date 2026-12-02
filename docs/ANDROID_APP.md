# Make the Android app (APK)

The APK is made by **PWABuilder** (free, by Microsoft) from your live website. It's a real
Android app: its own icon in the app drawer, full screen, no address bar, no "Netlify" anywhere.
Inside, it shows your DeepScan site, so every update you deploy reaches the app by itself.
You only make the APK **once**.

Do this **after** the site deploys without errors on Netlify.

## 1. Make the APK
1. On your PC, open **https://www.pwabuilder.com**.
2. Paste your site address, e.g. `https://YOUR-SITE.netlify.app`, then click **Start**.
3. Wait for the report card, then click **Package for stores**.
4. Under **Android**, click **Generate Package**.
5. Check these boxes and fields (leave everything else as it is):
   - **Package ID:** `com.deepscan.app`
   - **App name:** `DeepScan`   **Launcher name:** `DeepScan`
   - **Signing key:** `Create new`. Fill in your name and organisation (any text).
6. Click **Download Package**. You get a zip file.

## 2. Keep the key safe
Unzip it. Copy **`signing.keystore`** and **`signing-key-info.txt`** to Google Drive.
You need them only if you ever make a new APK (for example for the Play Store). Never upload them to GitHub.

## 3. Put the APK on your website
1. In the unzipped folder, find the file ending in **`.apk`**. Rename it to **`DeepScan.apk`**.
2. On GitHub, open the folder **`frontend/download`**, click **Add file > Upload files**,
   drag in `DeepScan.apk`, then **Commit changes**.

## 4. Remove the address bar (assetlinks.json)
1. In the unzipped folder, open **`assetlinks.json`** with Notepad. Select all and copy.
2. On GitHub, open **`frontend/.well-known/assetlinks.json`**, then click the pencil icon (Edit).
   (If that file isn't there: **Add file > Create new file**, and type the name `frontend/.well-known/assetlinks.json`.)
3. Delete what's in it, paste what you copied, then **Commit changes**.

Netlify redeploys by itself in about a minute.

## 5. Install it on your phone
1. If you added DeepScan to your home screen before, remove that icon first.
2. Open your site on the phone, go to **Get the app**, then tap **Download the app (APK)**.
3. Open the downloaded file. If Android asks, allow **Install unknown apps** for Chrome, then tap **Install**.
4. Open **DeepScan** from the app drawer. It opens full screen, with your logo on the splash screen.

If you still see an address bar at the top, step 4 isn't live yet: wait 5 minutes, close the app fully and open it again.

## Later
- **Code or model updates:** nothing to do. The app shows the latest site and offers new models by itself.
- **Play Store (optional):** the zip also has an `.aab` file. Upload that in Google Play Console (one-time $25 fee).
