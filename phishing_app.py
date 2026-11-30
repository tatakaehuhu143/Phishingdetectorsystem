"""
Phishing Link Checker - a small Flask app.

Run:  pip install flask  &&  python app.py   ->  http://127.0.0.1:5000

The checker NEVER visits the link. It scores the URL's structure with
well-known phishing heuristics, so it is safe to paste dangerous links.
Heuristics catch many phishing URLs but not all: treat the result as a
second opinion, not a guarantee.
"""
import ipaddress
import re
from urllib.parse import urlparse, unquote

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BRANDS = {
    "paypal": ["paypal.com"],
    "google": ["google.com", "gmail.com", "youtube.com"],
    "microsoft": ["microsoft.com", "live.com", "office.com", "outlook.com"],
    "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com"],
    "facebook": ["facebook.com", "fb.com"],
    "instagram": ["instagram.com"],
    "netflix": ["netflix.com"],
    "linkedin": ["linkedin.com"],
    "dropbox": ["dropbox.com"],
    "github": ["github.com"],
    "gcash": ["gcash.com"],
    "bdo": ["bdo.com.ph"],
    "bpi": ["bpi.com.ph"],
    "chase": ["chase.com"],
    "wellsfargo": ["wellsfargo.com"],
}
KEYWORDS = ["login", "log-in", "signin", "sign-in", "verify", "verification",
            "secure", "account", "update", "confirm", "password", "banking",
            "wallet", "suspend", "unlock", "billing", "invoice", "recover",
            "authenticate", "security-alert"]
SUSPICIOUS_TLDS = {"zip", "mov", "xyz", "top", "click", "link", "gq", "tk",
                   "ml", "cf", "ga", "work", "support", "country", "icu", "rest"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
              "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc"}
TWO_PART_SUFFIXES = {"co.uk", "com.au", "com.ph", "co.jp", "co.in", "com.br",
                     "org.uk", "gov.ph", "edu.ph", "net.ph", "org.ph", "co.nz"}


def split_host(host):
    """Return (subdomain, registered_label, suffix) using a simple heuristic."""
    parts = host.split(".")
    if len(parts) < 2:
        return "", host, ""
    n = 3 if ".".join(parts[-2:]) in TWO_PART_SUFFIXES and len(parts) >= 3 else 2
    suffix = ".".join(parts[-(n - 1):])
    label = parts[-n]
    sub = ".".join(parts[:-n])
    return sub, label, suffix


def normalize_lookalike(text):
    text = text.lower().replace("rn", "m").replace("vv", "w")
    return text.translate(str.maketrans("01345$", "oleass"))


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def analyze(raw):
    raw = raw.strip()
    if not raw:
        raise ValueError("Enter a link to check.")
    if len(raw) > 2048:
        raise ValueError("That link is too long to analyze (limit 2048 characters).")
    url = raw if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) else "http://" + raw
    p = urlparse(url)
    host = (p.hostname or "").lower().rstrip(".")
    if not host or " " in host:
        raise ValueError("That doesn't look like a valid link.")

    findings = []  # (points, title, detail)

    def flag(points, title, detail):
        findings.append({"points": points, "title": title, "detail": detail})

    sub, label, suffix = split_host(host)
    registered = f"{label}.{suffix}" if suffix else host
    is_ip = False
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        pass

    if is_ip:
        flag(35, "Uses an IP address instead of a domain",
             "Legitimate sites almost always use a name, not a raw IP address.")
    if p.scheme == "http":
        flag(12, "Not encrypted (HTTP)", "The link doesn't use HTTPS. Never enter passwords on it.")
    if "@" in p.netloc:
        flag(30, "Contains an @ symbol before the host",
             "Everything before @ is ignored by the browser, a trick used to disguise the real site.")
    if p.port and p.port not in (80, 443):
        flag(12, f"Unusual port ({p.port})", "Legitimate sites rarely use non-standard ports.")
    if host.startswith("xn--") or ".xn--" in host:
        flag(25, "Internationalized (punycode) domain",
             "Look-alike characters from other alphabets can imitate real brands.")
    if host in SHORTENERS:
        flag(20, "Link shortener", "The real destination is hidden. Expand the link before trusting it.")
    if len(url) > 100:
        flag(8, f"Very long URL ({len(url)} characters)", "Long URLs often hide the real domain or payload.")
    if not is_ip:
        dots = host.count(".")
        if dots >= 4:
            flag(15, f"Many subdomains ({dots} dots in host)",
                 "Attackers stack subdomains so a trusted name appears first.")
        if host.count("-") >= 3:
            flag(10, "Many hyphens in the domain", "Common in throwaway phishing domains.")
        if suffix.split(".")[-1] in SUSPICIOUS_TLDS:
            flag(15, f"Risky domain ending (.{suffix.split('.')[-1]})",
                 "This ending is cheap or free and heavily abused for phishing.")
        if re.search(r"\d{4,}", label):
            flag(8, "Long run of digits in the domain", "Often seen in auto-generated domains.")

    # Brand impersonation
    haystack_host = normalize_lookalike(host)
    for brand, official in BRANDS.items():
        if registered in official:
            continue
        in_sub = brand in normalize_lookalike(sub)
        in_label = brand in normalize_lookalike(label) and label != brand
        close = (len(label) >= 5 and 0 < edit_distance(normalize_lookalike(label), brand) <= 1)
        in_path = brand in unquote(p.path + "?" + (p.query or "")).lower()
        if in_sub or in_label or close:
            flag(40, f"Looks like it's imitating {brand.title()}",
                 f"The domain {registered} is not an official {brand.title()} domain "
                 f"({', '.join(official)}).")
            break
        if in_path and not is_ip:
            flag(15, f"Mentions {brand.title()} in the path",
                 f"The site is {registered}, not {official[0]}.")
            break

    hits = sorted({k for k in KEYWORDS if k in (host + p.path + (p.query or "")).lower()})
    if hits:
        flag(min(8 + 4 * len(hits), 22), "Urgent or credential-related words",
             "Found: " + ", ".join(hits) + ". Phishing pages lean on words like these.")
    if re.search(r"https?(://|%3a%2f%2f)", (p.path + "?" + (p.query or "")).lower()):
        flag(15, "Another URL is embedded inside the link", "Often used for redirects to the real attack page.")
    if p.path.count("//") or len(re.findall(r"%[0-9a-fA-F]{2}", raw)) >= 5:
        flag(8, "Heavy encoding or odd path", "Obfuscation can hide where the link really goes.")
    if re.search(r"\.(exe|scr|apk|bat|js|zip|rar|msi)$", p.path.lower()):
        flag(25, "Links straight to a downloadable file", "Don't open files from links you didn't expect.")

    # Reassuring signals (small, never enough on their own)
    positives = []
    if p.scheme == "https":
        positives.append("Uses HTTPS (this alone does not make a site safe).")
    for brand, official in BRANDS.items():
        if registered in official:
            positives.append(f"Domain matches an official {brand.title()} domain.")
            break

    score = min(100, sum(f["points"] for f in findings))
    if score >= 55:
        verdict = "phishing"
    elif score >= 25:
        verdict = "suspicious"
    else:
        verdict = "legit"

    return {
        "url": raw,
        "host": host,
        "registered_domain": registered,
        "score": score,
        "verdict": verdict,
        "findings": sorted(findings, key=lambda f: -f["points"]),
        "positives": positives,
    }


@app.post("/api/check")
def api_check():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(analyze(str(data.get("url", ""))))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Link Checker</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Public+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#eef2f4;--surface:#fff;--ink:#14232c;--muted:#5a6b75;--line:#cfd9de;
--ok:#1f7a4d;--warn:#b86e00;--bad:#b3261e;--accent:#14232c}
@media (prefers-color-scheme:dark){:root{--bg:#0f1a20;--surface:#17262e;--ink:#e8eff2;--muted:#93a6b0;--line:#2b3f49;
--ok:#4cc38a;--warn:#f0a53a;--bad:#ff6b61;--accent:#e8eff2}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Public Sans",system-ui,sans-serif}
main{max-width:720px;margin:0 auto;padding:56px 20px 80px}
h1{font:800 clamp(2.2rem,6vw,3.4rem)/1.05 Fraunces,Georgia,serif;margin:0 0 12px;letter-spacing:-.02em}
.lede{color:var(--muted);margin:0 0 28px;max-width:52ch}
form{display:flex;gap:10px;flex-wrap:wrap}
input{flex:1 1 280px;padding:14px 16px;font:inherit;color:var(--ink);background:var(--surface);
border:2px solid var(--line);border-radius:10px}
input:focus-visible,button:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
button{padding:14px 24px;font:600 1rem "Public Sans",sans-serif;color:var(--bg);background:var(--accent);
border:0;border-radius:10px;cursor:pointer}
button:disabled{opacity:.6;cursor:wait}
#result{margin-top:32px}
.verdict{background:var(--surface);border:2px solid var(--c);border-radius:14px;padding:24px}
.verdict h2{font:800 1.9rem/1.1 Fraunces,Georgia,serif;margin:0 0 6px;color:var(--c)}
.verdict p{margin:0;color:var(--muted);word-break:break-all}
.meter{height:10px;background:var(--line);border-radius:99px;margin:18px 0 6px;overflow:hidden}
.meter i{display:block;height:100%;width:0;background:var(--c);transition:width .6s ease}
.score{font-size:.9rem;color:var(--muted)}
h3{font:600 1.1rem Fraunces,Georgia,serif;margin:28px 0 8px}
ul{list-style:none;margin:0;padding:0}
li{background:var(--surface);border-left:5px solid var(--bad);border-radius:8px;padding:12px 16px;margin-bottom:8px}
li.pos{border-color:var(--ok)}
li b{display:block}li span{color:var(--muted);font-size:.93rem}
.err{color:var(--bad);font-weight:600}
.note{margin-top:36px;font-size:.88rem;color:var(--muted)}
@media (prefers-reduced-motion:reduce){.meter i{transition:none}}
</style>
</head>
<body>
<main>
<h1>Is this link safe to open?</h1>
<p class="lede">Paste a link below. It's analyzed by its structure only; the site is never visited.</p>
<form id="f">
  <input id="u" type="text" inputmode="url" autocomplete="off" spellcheck="false"
         placeholder="https://example.com/login" aria-label="Link to check" required>
  <button id="b">Check link</button>
</form>
<div id="result" aria-live="polite"></div>
<p class="note">This is a rule-based check. It spots common phishing tricks but can miss new
attacks, and a clean result doesn't guarantee safety. When in doubt, go to the site by typing its address yourself.</p>
</main>
<script>
const $ = s => document.querySelector(s);
const esc = s => s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const META = {
  legit:{t:"Looks legitimate",c:"var(--ok)",d:"No strong phishing signs found."},
  suspicious:{t:"Suspicious",c:"var(--warn)",d:"Some warning signs. Don't enter any personal details."},
  phishing:{t:"Likely phishing",c:"var(--bad)",d:"Multiple strong phishing signs. Don't open this link."}
};
$("#f").addEventListener("submit", async e => {
  e.preventDefault();
  const btn = $("#b"), out = $("#result");
  btn.disabled = true; btn.textContent = "Checking…";
  try {
    const r = await fetch("/api/check", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({url: $("#u").value})});
    const d = await r.json();
    if (!r.ok) { out.innerHTML = '<p class="err">'+esc(d.error||"Something went wrong.")+'</p>'; return; }
    const m = META[d.verdict];
    out.innerHTML = `
      <div class="verdict" style="--c:${m.c}">
        <h2>${m.t}</h2>
        <p>${m.d}</p>
        <div class="meter"><i></i></div>
        <div class="score">Risk score ${d.score}/100 · domain: ${esc(d.registered_domain)}</div>
      </div>
      ${d.findings.length ? '<h3>Warning signs</h3><ul>'+d.findings.map(f=>`<li><b>${esc(f.title)}</b><span>${esc(f.detail)}</span></li>`).join("")+'</ul>' : ''}
      ${d.positives.length ? '<h3>Good signs</h3><ul>'+d.positives.map(p=>`<li class="pos"><span>${esc(p)}</span></li>`).join("")+'</ul>' : ''}`;
    requestAnimationFrame(()=>{ out.querySelector(".meter i").style.width = Math.max(d.score,3)+"%"; });
  } catch (err) {
    out.innerHTML = '<p class="err">Couldn\'t reach the server. Is app.py running?</p>';
  } finally { btn.disabled = false; btn.textContent = "Check link"; }
});
</script>
</body>
</html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


if __name__ == "__main__":
    app.run(debug=False)
