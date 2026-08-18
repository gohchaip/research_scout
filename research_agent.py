#!/usr/bin/env python3
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from os import path

ENV_PATH = path.join(path.dirname(path.abspath(__file__)), ".env")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

TIMEOUT_SECONDS = 60
MAX_RETRIES = 3
REQUIRED_SETTINGS = ("API_BASE_URL", "API_KEY", "MODEL")
STEP_LIMIT = 8
RUN_FILE = path.join(path.dirname(path.abspath(__file__)), "last_run.json")


def load_env():
    settings = {}
    try:
        with open(ENV_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                settings[key.strip()] = value.strip().strip("\"'")
    except FileNotFoundError:
        print(f"Missing settings file: .env not found next to this script ({ENV_PATH}).")
        return None
    return settings


def get_settings():
    settings = load_env()
    if settings is None:
        sys.exit(1)
    missing = [name for name in REQUIRED_SETTINGS if not settings.get(name)]
    if missing:
        for name in missing:
            print(f"Missing setting: {name}")
        sys.exit(1)
    return (
        settings["API_BASE_URL"],
        settings["API_KEY"],
        settings["MODEL"],
    )


def print_error(error_type, message, body=None):
    print(f"Request failed - {error_type}: {message}")
    if body:
        print(f"Response body: {body}")


def get_retry_wait(httperror):
    retry_after = httperror.headers.get("Retry-After")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            try:
                wait_until = parsedate_to_datetime(retry_after)
                return max(0.0, (wait_until - datetime.now(timezone.utc)).total_seconds())
            except Exception:
                pass
    return 2.0


def post_chat_completion(api_base_url, api_key, model, prompt):
    url = api_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    body = json.dumps(payload).encode("utf-8")

    attempts = 0
    while True:
        attempts += 1
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                raw = response.read().decode("utf-8", errors="replace")
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    print_error("JSONDecodeError", "response body was not valid JSON", raw)
                    return None
        except urllib.error.HTTPError as error:
            response_body = None
            try:
                response_body = error.read().decode("utf-8", errors="replace")
            except Exception:
                pass

            if error.code == 429:
                reason = "you are being rate limited (HTTP 429)"
                wait = get_retry_wait(error)
            elif error.code >= 500:
                reason = f"the server returned an error (HTTP {error.code})"
                wait = 2.0
            else:
                print_error(f"HTTPError {error.code}", str(error), response_body)
                return None

            if attempts > MAX_RETRIES:
                print_error(f"HTTPError {error.code}", str(error), response_body)
                return None

            print(
                f"Waiting {wait:g} seconds before retrying: {reason} "
                f"(attempt {attempts} of {MAX_RETRIES + 1})."
            )
            time.sleep(wait)
        except Exception as error:
            print_error(type(error).__name__, str(error))
            return None


def report_failure(kind, resource, error):
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status is not None:
        print(f"{kind} failed: status {status} for {resource}")
    else:
        print(f"{kind} failed for {resource}: {type(error).__name__}: {error}")


def search_web(query):
    """Search the web for a query and return up to 5 results, each with a title, url and snippet; use this to find up-to-date or factual information that you do not already know."""
    from ddgs import DDGS

    results = []
    try:
        with DDGS() as ddgs:
            raw = ddgs.text(query, max_results=5)
        for item in raw or []:
            results.append(
                {
                    "title": item.get("title") or "",
                    "url": item.get("href") or item.get("url") or "",
                    "snippet": item.get("body") or item.get("snippet") or "",
                }
            )
    except Exception as error:
        report_failure("Search", query, error)
    return results


def read_webpage(url):
    """Fetch a web page at a given url and return its visible text, stripped of HTML and capped at 5000 characters; use this to read the content of a specific URL, for example one found by search_web."""
    import requests
    from bs4 import BeautifulSoup

    try:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS)
        if response.status_code >= 400:
            print(f"Page fetch failed: status {response.status_code} for {url}")
            return ""
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "head"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:5000]
    except Exception as error:
        report_failure("Page fetch", url, error)
        return ""


def parse_agent_reply(raw):
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def format_state(state):
    if not state:
        return "Nothing has happened yet."
    lines = []
    for entry in state:
        if entry["action"] == "NOTE":
            lines.append(f"Step {entry['step']} (note): {entry['observation']}")
            continue
        if entry["action"] == "SEARCH":
            if not entry["observation"]:
                obs = "Search returned no usable results."
            else:
                parts = []
                for i, result in enumerate(entry["observation"], 1):
                    title = result.get("title") or ""
                    url = result.get("url") or ""
                    snippet = result.get("snippet") or ""
                    parts.append(f"{i}. {title} ({url}): {snippet}")
                obs = "\n".join(parts)
        else:
            if not entry["observation"]:
                obs = "Page did not load or returned no readable text."
            else:
                obs = entry["observation"]
        lines.append(f"Step {entry['step']}: {entry['action']} on {entry['detail']!r} ->\n{obs}")
    return "\n\n".join(lines)


def build_agent_prompt(goal, state, step):
    tools = (
        "You have three tools available:\n"
        "- SEARCH: given a query, returns up to 5 web search results, each with a title, url and snippet.\n"
        "- READ: given a url, returns the visible text of that web page (up to 5000 characters; "
        "it may contain navigation and menus, so do not assume it is clean).\n"
        "- FINISH: Write the report. Only choose this after you have read at least three different "
        "web pages. Base the report on the text of those pages. Search result titles and snippets "
        "are not enough on their own. Price tickers, shop pages and product listings give you a "
        "number but no explanation, so prefer news articles, analysis and official sources when "
        "you choose what to read.\n"
    )
    reply_shapes = (
        '{"reason": "one short sentence", "action": "SEARCH", "query": "..."}\n'
        '{"reason": "one short sentence", "action": "READ", "url": "..."}\n'
        '{"reason": "one short sentence", "action": "FINISH", "report": "..."}'
    )
    return f"""You are a research agent working on this question: {goal}

You have at most {STEP_LIMIT} steps in total. This is step {step} of {STEP_LIMIT}.
You must call FINISH no later than step {STEP_LIMIT}.

{tools}

FINISH is only accepted after you have successfully read at least three different web
pages; otherwise it is refused and you must keep going.

Here is everything that has happened so far:
{format_state(state)}

Reply with ONLY a JSON object and nothing else, in exactly one of these three shapes:
{reply_shapes}

Your FINISH report must be a research brief with separate sections titled Findings,
Comparison and Recommendation, each as its own plain-text heading line. End every
finding with the URL it came from, in square brackets like [https://example.com].
If a finding comes from your own knowledge rather than from a page you read, end it
with [no source] instead."""


def summarize_observation(action, observation):
    if action == "SEARCH":
        if not observation:
            return "No usable search results (search failed or returned nothing)."
        titles = [r.get("title") or r.get("url") for r in observation]
        joined = "; ".join(str(t) for t in titles if t)
        return f"Found {len(titles)} result(s): {joined}"
    if not observation:
        return "Page did not load or returned no readable text."
    return f"Fetched {len(observation)} characters: {observation[:80]}..."


def read_urls(state):
    return [entry["detail"] for entry in state if entry["action"] == "READ"]


def pages_read(state):
    seen = set()
    pages = []
    for entry in state:
        if entry["action"] == "READ" and entry["observation"] and entry["detail"] not in seen:
            seen.add(entry["detail"])
            pages.append(entry["detail"])
    return pages


def also_found_sources(state):
    opened = set(read_urls(state))
    seen = set()
    found = []
    for entry in state:
        if entry["action"] == "SEARCH":
            for result in entry["observation"]:
                url = result.get("url")
                if url and url not in opened and url not in seen:
                    seen.add(url)
                    found.append(url)
    return found


def collect_sources(state):
    return pages_read(state) + also_found_sources(state)


def print_research_brief(question, state, report):
    print("\n=== RESEARCH BRIEF ===")
    print(f"Question: {question}")
    print()
    print(report)
    print()
    print("Pages read:")
    for url in pages_read(state):
        print(f"- {url}")
    print()
    print("Also found:")
    for url in also_found_sources(state):
        print(f"- {url}")


def save_run(question, state, report, finished, steps_used):
    record = {
        "question": question,
        "state": state,
        "report": report,
        "finished": finished,
        "steps_used": steps_used,
        "step_limit": STEP_LIMIT,
    }
    with open(RUN_FILE, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def contains_recommendation(report):
    lines = [line.strip().lower() for line in (report or "").splitlines()]
    for i, line in enumerate(lines):
        if line.startswith("recommendation"):
            same_line = line[len("recommendation"):].strip(": -")
            has_followup = any(rest for rest in lines[i + 1:] if rest)
            if same_line or has_followup:
                return True
    return False


def evaluate_run(record):
    state = record.get("state", [])
    report = record.get("report", "")
    steps_used = record.get("steps_used", 0)
    sources = collect_sources(state)

    checks = []
    checks.append(("The search tool was used at least once", any(e["action"] == "SEARCH" for e in state)))
    checks.append(("More than one distinct source was consulted", len(sources) > 1))
    checks.append(("The run stayed within the step limit", steps_used <= STEP_LIMIT))
    checks.append(("The brief contains a recommendation", contains_recommendation(report)))
    checks.append(("The brief lists at least three sources", len(sources) >= 3))
    return checks


def run_evaluation():
    if not path.exists(RUN_FILE):
        print(f"No completed run found at {RUN_FILE}. Run the agent first.")
        sys.exit(1)
    with open(RUN_FILE, encoding="utf-8") as f:
        record = json.load(f)

    checks = evaluate_run(record)
    passed = 0
    for description, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}: {description}")
        if ok:
            passed += 1
    print(f"\nScore: {passed}/{len(checks)}")
    sys.exit(0 if passed == len(checks) else 1)


def main():
    question = input("Enter your research question: ").strip()
    print(f"Your research question: {question}")

    api_base_url, api_key, model = get_settings()

    state = []
    report = ""
    finished = False
    steps_used = 0

    for step in range(1, STEP_LIMIT + 1):
        prompt = build_agent_prompt(question, state, step)

        data = post_chat_completion(api_base_url, api_key, model, prompt)
        if data is None:
            sys.exit(1)

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            print("Error: the reply did not contain choices[0].message.content.")
            print("Full response body:")
            print(json.dumps(data, indent=2, ensure_ascii=False))
            sys.exit(1)

        parsed = parse_agent_reply(content)
        if parsed is None:
            print("Error: the model reply was not valid JSON after removing code fences.")
            print("Raw reply:")
            print(content)
            sys.exit(1)

        action = parsed.get("action")
        reason = parsed.get("reason", "")
        if action not in ("SEARCH", "READ", "FINISH"):
            print("Error: the model returned an action that is not SEARCH, READ or FINISH.")
            print("Raw reply:")
            print(content)
            sys.exit(1)

        steps_used = step

        print(f"Step {step}/{STEP_LIMIT}")
        print(f"Reason: {reason}")

        if action == "FINISH":
            report = parsed.get("report", "")
            print("Action: FINISH")
            read_pages = pages_read(state)
            if not report or not report.strip():
                print("FINISH refused: the report is empty.")
                print()
                state.append(
                    {
                        "step": step,
                        "action": "NOTE",
                        "observation": (
                            "FINISH was refused because the report was empty. "
                            "Provide a non-empty report when you call FINISH again."
                        ),
                    }
                )
                continue
            if len(read_pages) < 3:
                print(f"FINISH refused: only {len(read_pages)} different page(s) read; at least 3 required.")
                print()
                state.append(
                    {
                        "step": step,
                        "action": "NOTE",
                        "observation": (
                            f"FINISH was refused because you have read only {len(read_pages)} different "
                            "web page(s); at least three are required. Choose READ next."
                        ),
                    }
                )
                continue
            print_research_brief(question, state, report)
            finished = True
            break

        if action == "SEARCH":
            query = parsed.get("query", "")
            if not query:
                print("Error: SEARCH action did not include a query.")
                print("Raw reply:")
                print(content)
                sys.exit(1)
            print("Action: SEARCH")
            observation = search_web(query)
            detail = query
        else:
            url = parsed.get("url", "")
            if not url:
                print("Error: READ action did not include a url.")
                print("Raw reply:")
                print(content)
                sys.exit(1)
            print("Action: READ")
            if url in set(read_urls(state)):
                print(f"READ refused: {url} has already been read.")
                print()
                state.append(
                    {
                        "step": step,
                        "action": "NOTE",
                        "observation": (
                            f"READ was refused because you already read {url}. "
                            "Choose a URL you have not read yet."
                        ),
                    }
                )
                continue
            observation = read_webpage(url)
            detail = url

        print(f"Observation: {summarize_observation(action, observation)}")
        print()

        state.append(
            {
                "step": step,
                "action": action,
                "detail": detail,
                "observation": observation,
            }
        )

    if not finished:
        print(f"\nStep limit of {STEP_LIMIT} reached before an accepted FINISH.")
        print("The research was not completed.")

    save_run(question, state, report, finished, steps_used)

    if not finished:
        sys.exit(1)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--eval":
        run_evaluation()
    elif args and args[0] == "search":
        query = " ".join(args[1:]).strip()
        if not query:
            print("Usage: python research_agent.py search \"<query>\"")
            sys.exit(1)
        for result in search_web(query):
            print(f"Title: {result['title']}")
            print(f"URL: {result['url']}")
            print(f"Snippet: {result['snippet']}")
            print()
    elif args and args[0] == "read":
        url = " ".join(args[1:]).strip()
        if not url:
            print("Usage: python research_agent.py read <url>")
            sys.exit(1)
        print(read_webpage(url))
    else:
        main()
