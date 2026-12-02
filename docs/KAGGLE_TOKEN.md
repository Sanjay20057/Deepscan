# Get your Kaggle token (beginner steps)

The training notebook downloads two datasets from Kaggle. Kaggle only lets
signed-in people download, so the notebook needs a **token**: a long password
that belongs to your Kaggle account. You make it once and paste it into Colab.
You don't download any dataset yourself.

Do this in **each** Google account you train with (account 1 and account 2).
You can use the same Kaggle token in both.

---

## Step 1: make a Kaggle account

1. Go to https://www.kaggle.com and click **Register** (top right).
2. Choose **Register with Google** and pick your Google account. Accept the terms.
3. You're in when you see your profile picture in the top-right corner.

## Step 2: create the token

1. Click your **profile picture** (top right) → **Settings**.
   (Or open https://www.kaggle.com/settings directly.)
2. Scroll down to the section called **API**.
3. Click **Generate New Token**.
4. Kaggle shows a long code (it may start with `KGAT_`). Click the **copy** button next to it.
   Keep this window open until Step 3 is done: Kaggle may only show it once. If you lose it, just generate a new one.

> Your Kaggle page may also offer **Create Legacy API Key**. That downloads a
> small file called `kaggle.json`. It works too; see *Option B* below.

## Step 3: give the token to Colab (Option A, recommended)

1. Open `DeepScan_Training.ipynb` in Colab.
2. In the left bar, click the **key icon** (its tooltip says *Secrets*).
3. Click **+ Add new secret**.
4. In **Name**, type exactly: `KAGGLE_API_TOKEN`
5. In **Value**, paste the token you copied.
6. Switch on the **Notebook access** toggle next to it.

That's it. When you run step 5 of the notebook it prints
`Kaggle API token loaded from Colab Secrets`.

Colab keeps the secret in your Google account, so next time it's already there.

## Option B: the `kaggle.json` file

1. On https://www.kaggle.com/settings → **API** → **Create Legacy API Key**. A file named `kaggle.json` downloads.
2. Run step 5 of the notebook. It shows a **Choose Files** button: pick `kaggle.json` from your Downloads folder.
3. The notebook saves a copy in your Drive (`MyDrive/DeepScan/kaggle.json`) so it won't ask again.

## Keep it safe

* The token is like a password. Don't paste it in chats, screenshots or GitHub.
* If it leaks: Kaggle Settings → API → **Expire** it, then generate a new one.

## If something goes wrong

| Message in the notebook | What to do |
|---|---|
| `401 Unauthorized` | The token is wrong or expired. Generate a new one and update the Colab secret. |
| `403 Forbidden` | Open the dataset page once while signed in (links below) and accept any terms shown. |
| `SecretNotFoundError` then an upload button | The secret name is misspelled or *Notebook access* is off. Fix it, or just upload `kaggle.json`. |

Dataset pages (to check they open for you):
* https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images
* https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
