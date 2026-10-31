#!/usr/bin/env python3
"""Preview the KosmicKrisp review series; --publish creates fork-only draft MRs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

PROJECT = 'niltonperimneto/mesa'
HOST = 'https://gitlab.freedesktop.org'
URL = HOST + '/' + PROJECT
API = HOST + '/api/v4/projects/' + quote(PROJECT, safe='')
PROTECTED = ('src/asahi/', 'src/gallium/drivers/asahi/',
             'src/gallium/drivers/nouveau/', 'src/intel/compiler/jay/',
             'src/nouveau/', 'src/panfrost/', 'src/gallium/drivers/panfrost/',
             'src/imagination/')


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def fork_remote(url):
    return url.rstrip('/').removesuffix('.git') in {
        URL, 'git@gitlab.freedesktop.org:' + PROJECT,
        'ssh://git@gitlab.freedesktop.org/' + PROJECT,
    }


def credential():
    token = os.environ.get('GITLAB_TOKEN')
    if token:
        return token
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_ASKPASS='/bin/false')
    result = subprocess.run(
        ['git', 'credential', 'fill'],
        input='protocol=https\nhost=gitlab.freedesktop.org\npath=' + PROJECT + '\n\n',
        text=True, capture_output=True, timeout=8, env=env,
    )
    fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if result.returncode or not fields.get('password'):
        raise ValueError('Set GITLAB_TOKEN or configure a noninteractive GitLab credential helper')
    return fields['password']


def request(path, token, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(API + path, data=body, headers={
        'PRIVATE-TOKEN': token, 'Content-Type': 'application/json',
    })
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def validate(manifest):
    for action in ((), ('--push',)):
        urls = git('remote', 'get-url', *action, '--all', 'origin').splitlines()
        if not urls or not all(fork_remote(url) for url in urls):
            raise ValueError('origin must fetch and push only ' + PROJECT)
    previous = manifest['base_commit']
    target = 'main'
    seen = set()
    for stage in manifest['stages']:
        source = stage['source_branch']
        if not source.startswith('review/kk-') or source in seen:
            raise ValueError('Invalid or repeated review source branch: ' + source)
        seen.add(source)
        if stage['target_branch'] != target:
            raise ValueError('Broken target chain for ' + source)
        sha = git('rev-parse', '--verify', 'refs/heads/' + source)
        if git('rev-parse', sha + '^') != previous or git('rev-list', '--count', previous + '..' + sha) != '1':
            raise ValueError('Each stage must be one commit on its predecessor: ' + source)
        if 'Generated-by: LLM' not in git('show', '-s', '--format=%B', sha).splitlines():
            raise ValueError('Missing AI trailer: ' + source)
        changed = git('diff', '--name-only', previous, sha).splitlines()
        if not changed or any(p.startswith(PROTECTED) for p in changed):
            raise ValueError('Empty or prohibited diff: ' + source)
        subprocess.run(['git', 'diff', '--check', previous, sha], check=True)
        stage['sha'] = sha
        previous, target = sha, source


def description(stage):
    refs = ', '.join('[!' + str(i) + '](' + HOST + '/mesa/mesa/-/merge_requests/' + str(i) + ')'
                     for i in stage['upstream_mrs'])
    text = stage['description']
    if refs:
        text += '\n\nSource context: ' + refs + '.'
    text += ('\n\nThis draft targets `' + stage['target_branch'] + '` so its diff contains only this step. '
             'After the predecessor lands, retarget to fork `main` and rerun the affected checks. '
             'Preserve source branches while later drafts depend on them.')
    text += ('\n\nValidation: ' + stage['validation'] + ' '
             'The [review record](' + URL + '/-/blob/review/kk-32-review-publication/'
             'docs/kosmickrisp/upstream-integration.md) records provenance and remaining gates. '
             'Real macOS/Metal builds and applicable GPU results are required before merge. '
             'Research modes and native experimental options remain disabled by default.')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--results', type=Path, help='write resumable publication results to this JSON file')
    args = parser.parse_args()
    os.chdir(git('rev-parse', '--show-toplevel'))
    manifest = json.loads(Path('docs/kosmickrisp/review-series.json').read_text())
    if manifest['project'] != PROJECT:
        raise ValueError('Only the user fork may receive these drafts')
    validate(manifest)
    stages = manifest['stages']
    if not args.publish:
        for s in stages:
            print(f"Draft: {s['title']}\n{s['source_branch']} -> {s['target_branch']} ({s['sha'][:12]})\n\n{description(s)}\n")
        print('Preview only: no network requests or remote changes.')
        return
    if git('status', '--porcelain'):
        raise ValueError('Commit working-tree changes before publishing')
    token = credential()
    project = request('', token)
    if project['path_with_namespace'] != PROJECT:
        raise ValueError('Unexpected API project')
    if request('/repository/branches/main', token)['commit']['id'] != manifest['base_commit']:
        raise ValueError('Fork main changed; rebase and revalidate the series before publishing')
    existing = {}
    for s in stages:
        mrs = request('/merge_requests?' + urlencode({'state': 'opened', 'source_branch': s['source_branch']}), token)
        if len(mrs) > 1 or any(m['target_branch'] != s['target_branch'] or
                               m['target_project_id'] != project['id'] or
                               m['source_project_id'] != project['id'] or
                               not m['draft'] for m in mrs):
            raise ValueError('Conflicting existing MR for ' + s['source_branch'])
        existing[s['source_branch']] = mrs[0] if mrs else None
    with tempfile.TemporaryDirectory(prefix='kk-fork-push-') as directory:
        askpass = Path(directory) / 'askpass.py'
        askpass.write_text("#!/usr/bin/env python3\nimport os,sys\nprint('oauth2' if 'Username' in sys.argv[1] else os.environ['KK_PUSH_TOKEN'])\n")
        askpass.chmod(0o700)
        env = dict(os.environ, GIT_ASKPASS=str(askpass), GIT_TERMINAL_PROMPT='0', KK_PUSH_TOKEN=token)
        subprocess.run(['git', '-c', 'credential.helper=', 'push', '--atomic', 'origin',
                        *['refs/heads/' + s['source_branch'] + ':refs/heads/' + s['source_branch'] for s in stages]],
                       env=env, check=True, timeout=180)
    results = []
    for s in stages:
        mr = existing[s['source_branch']]
        if mr is None:
            mr = request('/merge_requests', token, {
                'source_branch': s['source_branch'], 'target_branch': s['target_branch'],
                'title': 'Draft: ' + s['title'], 'description': description(s),
                'remove_source_branch': False, 'squash': False,
            })
        results.append({'branch': s['source_branch'], 'target': s['target_branch'], 'url': mr['web_url']})
        if args.results:
            args.results.write_text(json.dumps(results, indent=2) + '\n')
        print(mr['web_url'], flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        raise SystemExit('Publication stopped: ' + str(error)) from None
