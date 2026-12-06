#!/usr/bin/env python3
"""Audit all-feature public rustdoc exports and generate their tutorial index.

Build staged-math public docs with --all-features --no-deps first, within the
resource wrapper. This script executes no numerical producer or GPU operation.
"""
from pathlib import Path
from html.parser import HTMLParser
import argparse
import json
import re

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'target/staged-build/doc/staged_math'
CATALOG = ROOT / 'tests/staged-math-consumer/public_api_catalog.json'
INDEX = ROOT / 'crates/staged-math/docs/PUBLIC-API.md'


class ExportLinks(HTMLParser):
    """Read rustdoc's exported-item inventory rather than private source modules."""
    def __init__(self):
        super().__init__()
        self.links = set()

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        link = attributes.get('href', '')
        if tag == 'a' and re.fullmatch(r'(?:[a-z_]+/)*(?:struct|enum|trait|fn|type|macro|constant)\.[A-Za-z_0-9]+\.html', link):
            self.links.add(link)


class Members(HTMLParser):
    """Keep own method signatures/impl bounds, fields, variants and associated items.

    Standard blanket implementations and num-complex's own native payload API
    are delegated references. Their own methods are not claimed as our grammar.
    """
    def __init__(self):
        super().__init__()
        self.member = None
        self.implementation = ''
        self.header = None
        self.section = None
        self.source = ''
        self.text = []
        self.members = {}
        self.fields = set()
        self.declaration = []
        self.in_declaration = False

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        identifier = attributes.get('id', '')
        if tag == 'pre' and 'item-decl' in attributes.get('class', '').split():
            self.in_declaration = True
        if tag == 'section':
            self.section = identifier
            if identifier.startswith('impl-'):
                self.implementation = ''
            self.member = identifier if identifier.startswith(('method.', 'tymethod.', 'associatedconstant.', 'associatedtype.')) else None
            self.source = ''
            self.text = []
        if identifier.startswith(('structfield.', 'variant.')) and not identifier.endswith('.fields'):
            self.fields.add(identifier)
        if tag == 'a' and 'src' in attributes.get('class', '').split():
            self.source = attributes.get('href', '')
        if tag in ['h3', 'h4'] and 'code-header' in attributes.get('class', '').split():
            self.header = tag
            self.text = []

    def handle_data(self, data):
        if self.in_declaration:
            self.declaration.append(data)
        if self.header:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == 'pre':
            self.in_declaration = False
        if tag == self.header:
            signature = ' '.join(''.join(self.text).split())
            if self.section and self.section.startswith('impl-'):
                self.implementation = signature
            elif self.member and any('/' + crate + '/' in self.source for crate in ['staged_math', 'staged_compute']):
                name = re.sub(r'-\d+$', '', self.member)
                self.members.setdefault(name, set()).add(self.implementation + ' :: ' + signature)
            self.header = None
        if tag == 'section':
            self.section = self.member = None


def chapter(page):
    """Explicit public-role navigation; a new export in a new layer fails review."""
    prefix = page.split('/')[0] if '/' in page else ''
    item = page.rsplit('/', 1)[-1].split('.')[1]
    if prefix == 'domain':
        return '4. Mathematical indices and borrowed views' if item in ['Axis', 'Index', 'IndexSet', 'Selection'] else '2. Scalar-only programs'
    if prefix == 'scalar':
        if item in ['Scalar', 'Literal', 'ScalarOperand']:
            return '3. Definitions, initializers and source data'
        if item in ['ScalarState', 'ScalarObservation', 'PreparedScalar', 'ScalarUpdate', 'BindingReport', 'ObjectBinding']:
            return '5. Preparation, environment and joint binding'
        return '2. Scalar-only programs'
    if prefix == 'initialization':
        return '3. Definitions, initializers and source data'
    if prefix in ['input', 'serialization']:
        return '9. Observation, sparse traversal and persistence'
    if prefix == 'algorithm':
        if page.startswith('algorithm/random/'):
            return '11. Random initialization and reproducible streams'
        if page.startswith(('algorithm/categorical/', 'algorithm/sampling/')):
            return '12. Categorical state and exact weighted selection'
        if page.startswith('algorithm/coordinates/'):
            return '14. Coordinate maps and numerical bases'
        if page.startswith('algorithm/fourier/'):
            return '15. Explicit Fourier transforms'
        return '8. Dense linear algebra and reusable factorizations'
    if prefix in ['structure', 'formulation']:
        return '13. Topologies, fields and neighborhood structures'
    if prefix == 'tensor':
        return '9. Observation, sparse traversal and persistence' if item.endswith('Observation') or item == 'StoredEntry' else '4. Mathematical indices and borrowed views'
    if prefix == 'execution':
        if item in ['InitializableObject', 'Initializers', 'MathematicalModel', 'ModelInputSource', 'ModelInputSchema', 'ModelInputObject', 'ModelInputBatch', 'PreparedModelInputSource', 'prepare_model_inputs_from']:
            return '16. Model declarations and late batch inputs'
        return '10. Retained execution and orchestration boundaries' if 'Stateful' in item or item in ['Update', 'UpdatePlan', 'StateCheckpoint', 'STATE_CHECKPOINT_SCHEMA_VERSION'] else '5. Preparation, environment and joint binding'
    assert not prefix, 'New public layer needs a tutorial chapter: ' + page
    return '3. Definitions, initializers and source data' if item in ['integer', 'real'] else '6. Explicit ownership, destinations and errors'


def inventory():
    """Snapshot exported roles and own signatures, excluding generated private redirects."""
    links = ExportLinks()
    links.feed((DOCS / 'all.html').read_text())
    items = {}
    for page in sorted(links.links):
        parser = Members()
        parser.feed((DOCS / page).read_text())
        items[page] = {'chapter': chapter(page),
                       'declaration': ' '.join(''.join(parser.declaration).split()),
                       'fields_and_variants': sorted(parser.fields),
                       'methods': {name: sorted(signatures) for name, signatures in sorted(parser.members.items())}}
    modules = re.findall(r'^pub mod ([a-z_]+);', (ROOT / 'crates/staged-math/src/lib.rs').read_text(), re.MULTILINE)
    assert all((DOCS / module / 'index.html').is_file() for module in modules)
    # Direct native construction is an explicit advanced boundary, not a second
    # construction route exported beside the ordinary Scalar declaration.
    assert 'scalar/native/struct.ScalarValue.html' in items
    assert 'scalar/struct.ScalarValue.html' not in items
    return {'modules': sorted(modules), 'scope': 'all-feature exported items; own methods include generated overloads and compute re-exports; standard blanket/num-complex methods delegated',
            'items': items}


def index(data):
    """Render readable family navigation without duplicating thousands of overloads."""
    lines = ['# Public API and tutorial coverage', '',
             'Generated from all-feature public rustdoc. This accounts for exported names,',
             'fields/variants and own method signatures, including generated overloads.',
             'It is a documentation inventory, not numerical or backend qualification.',
             'The [tutorial](TUTORIAL.md) explains each family and links runnable specialist',
             'lessons; [coverage](COVERAGE.md) states actual support. Build `cargo doc` to',
             'read the complete signatures, trait bounds and per-method contracts.', '',
             'Public modules: ' + ', '.join('`' + module + '`' for module in data['modules']) + '.', '',
             'Standard Rust trait implementations follow their standard contracts.',
             '`ComplexValue` delegates its native interoperability API to num-complex;',
             'our checked numerical capability implementations are inventoried here.', '',
             '| Exported item | Tutorial lesson | Own methods and public data |',
             '| --- | --- | --- |']
    for page, item in data['items'].items():
        # Prefix before the final item kind is retained as the public module path.
        display = page.replace('.html', '').replace('/', '::')
        display = re.sub(r'(?:struct|enum|trait|fn|type|macro|constant)\.', '', display)
        members = sorted({key.split('.', 1)[1] for key in item['methods']} | {key.split('.', 1)[1].replace('.field.', '.') for key in item['fields_and_variants']})
        lesson = item['chapter']
        anchor = re.sub(r'[^a-z0-9 -]', '', lesson.lower()).replace(' ', '-')
        summary = ', '.join('`' + member + '`' for member in members) or 'Marker, role bound, free function, macro or constant; see its public rustdoc contract.'
        if display == 'ResultWriter':
            summary = 'Every method is listed in the operation catalog below; overload signatures are retained in the reviewed JSON inventory.'
        lines.append(f'| `{display}` | [{lesson}](TUTORIAL.md#{anchor}) | {summary} |')
    methods = data['items']['struct.ResultWriter.html']['methods']
    lines += ['', '## ResultWriter operation catalog', '',
              'Each name below may have several source/destination/domain overloads. The',
              'ownership lesson applies to each existing overload; a missing overload is',
              'not inferred from this index. Read the role-specific signature in rustdoc.', '',
              ', '.join('`' + name.split('.', 1)[1] + '`' for name in methods) + '.', '',
              'The [reviewed machine-readable inventory](../../../tests/staged-math-consumer/public_api_catalog.json)',
              'retains every own signature and implementation bound. The audit rejects an',
              'added/removed export, method overload or signature until the documentation',
              'inventory is explicitly reviewed and regenerated. A regenerated inventory',
              'does not itself prove that prose or numerical tests are complete.', '',
              'Verification: build all-feature public docs, then run',
              '`python3 tests/staged-math-consumer/audit_public_api.py`. Use `--write` only',
              'after reviewing corresponding tutorial changes; frozen numerical assets are',
              'never generated or modified by this audit.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    data = inventory()
    content = json.dumps(data, indent=2, sort_keys=True) + '\n'
    rendered = index(data)
    if args.write:
        CATALOG.write_text(content)
        INDEX.write_text(rendered)
    else:
        assert CATALOG.read_text() == content, 'Public API changed: review tutorial and regenerate the inventory'
        assert INDEX.read_text() == rendered, 'Public API index differs from reviewed inventory'
    count = sum(len(signatures) for item in data['items'].values() for signatures in item['methods'].values())
    print(f'Public API documentation audit: PASS ({len(data["items"])} exported items, {count} own signatures; no numerical baseline execution)')


if __name__ == '__main__':
    main()
