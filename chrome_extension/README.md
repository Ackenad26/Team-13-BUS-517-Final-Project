# Lucky Bite for Chrome

While you browse a product on **Target, Walmart, Whole Foods or Amazon**, Lucky Bite reads the page you are
looking at (name, barcode, ingredients, "Contains" line, nutrition panel) and shows a panel with:

- the **health score** (0 to 100),
- **OK for you / Not for you / Check the label** for the restrictions you picked, with the reason for each,
- up to **3 healthier swaps** that are safe for you, with links to the stores.

It uses the same Lucky Bite server as the website and the phone app, running on your computer.

## Set up (2 minutes)

1. Start Lucky Bite in the project folder: `python3 demo_app.py` (leave it running).
2. In Chrome, open `chrome://extensions`.
3. Turn on **Developer mode** (top right).
4. Click **Load unpacked** and pick this **`chrome_extension`** folder.
5. Click the puzzle-piece icon in the toolbar and pin **Lucky Bite**. Click it to pick your diet and allergies.
6. Open any product page, for example
   https://www.target.com/p/siete-sour-cream-and-onion-kettle-chips-5-5oz/-/A-94742816

The round Lucky Bite button in the bottom-right corner shows the health score; its color is your verdict
(green OK, red not for you, orange check the label). Click it to show or hide the panel.

## How it works

- `content.js` runs only on the four stores' sites. On a product page it sends the page to `background.js`.
- `background.js` posts it to `http://localhost:8000/api/page`; the server reads the page with
  `ml/store_page.py` and answers like a normal search (database first, then the ML models).
  Because the page comes from your own browser, store robot checks don't get in the way.
- When the store switches products without reloading, the page is fetched again so the facts match.
- `panel.html` / `panel.js` draw the answer. Restrictions are kept in Chrome's sync storage.

Lucky Bite is a heads-up, not a guarantee: with a serious allergy, always read the package.
