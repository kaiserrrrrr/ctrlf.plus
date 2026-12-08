# CtrlF.plus

**Find text by meaning, not just by words.**
 
CtrlF.plus is a browser search tool that works like Ctrl+F and adds a language model on top. Type a question or a phrase and it highlights the passages that answer it, even when they use different words. The model used is [kaiserrrrrr/ctrlfplus](https://huggingface.co/kaiserrrrrr/ctrlfplus), a fine-tuned version of `snowflake-arctic-embed-s`, and it runs entirely in the browser.

---
 
## Why CtrlF.plus?
 
* **Works like Ctrl+F:** Exact and partial word matching, so `var` finds `variable` and `variables`.
* **Finds meaning:** A query such as "how do plants make their own food" finds a paragraph about photosynthesis, although none of the words match.
* **No server:** The model runs in the browser through Transformers.js. Page content never leaves the page.
* **Leaves the page unchanged:** Highlights use the CSS Custom Highlight API, so the page's markup is not modified.
* **Reads text files too:** Plain-text files that Chrome displays as text, such as `.txt`, `.md`, `.json`, `.csv`, and source code, can be searched the same way.
 
---

## Installation
 
**Bookmarklet** (*recommended*):
 
1. Create a new bookmark and set its URL to the following, all on one line:
 
```js
javascript:(function(){if(window.__sf){window.__sf.toggle();return;}const s=document.createElement('script');s.type='module';s.src='https://cdn.jsdelivr.net/gh/kaiserrrrrr/ctrlf.plus@latest/ctrlf.plus.js';document.documentElement.appendChild(s);})();
```
 
2. Open any page and click the bookmark. The search panel opens in the top right, or at the bottom on narrow screens. Click the bookmark again to show or hide it.

---
 
## How it works
 
```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant F as ctrlf.plus.js
    participant HF as Hugging Face
    participant D as DOM (Web Page)
 
    Note over B, D: Initialization
 
    B->>F: Load script from bookmarklet
    activate F
    F->>HF: Fetch model, cached after first use
    F->>D: Walk visible text and group it by block element
    F->>F: Embed passages with CLS pooling and normalisation
    deactivate F
 
    Note over B, D: Search
 
    B->>F: Query typed in the panel
    activate F
    F->>F: Embed query with the retrieval prefix
    F->>F: Score semantic similarity, exact words and phrases
    F->>D: Highlight matches with the CSS Custom Highlight API
    F->>B: Scroll to the best match
    deactivate F
```
 
The model is loaded from [Kaiserrrrrr/ctrlfplus](https://huggingface.co/Kaiserrrrrr/ctrlfplus) on Hugging Face. Its first download is about 33 MB and is cached in the browser after that.
 
---
 
## Browsers supported
 
| [<img src="https://raw.githubusercontent.com/alrra/browser-logos/master/src/chrome/chrome_48x48.png" alt="Chrome" width="24px" height="24px" />](http://godban.github.io/browsers-support-badges/)<br/>Chrome | [<img src="https://raw.githubusercontent.com/alrra/browser-logos/master/src/edge/edge_48x48.png" alt="Edge" width="24px" height="24px" />](http://godban.github.io/browsers-support-badges/)<br/>Edge |
| --------- | --------- |
| Chrome 105 and later | Edge 105 and later |
 
Highlighting depends on the CSS Custom Highlight API, which requires Chrome 105 or later. Other browsers have not been tested.
 
---

## License
 
&copy; CtrlF.plus 2026. Code released under the [GNU Affero General Public License v3.0](https://github.com/kaiserrrrrr/ctrlf.plus/blob/master/LICENSE). 
