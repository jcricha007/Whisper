"""Display-independent desktop client of the public qualification services.

The client does not calculate or cache validation outcomes. Every inspect/action
calls the same service as the CLI and re-verifies its input artifacts.
"""
from __future__ import annotations

from pathlib import Path


class BenchmarkSession:
    def __init__(self):
        self.campaign_path: Path | None = None
        self.campaign_kind: str | None = None

    @staticmethod
    def _services(kind):
        if kind == 'execution':
            from whisper.execution_campaign import (create_execution_campaign,
                execution_campaign_status, advance_execution_campaign,
                retry_execution_campaign_case, cancel_execution_campaign)
            return (create_execution_campaign, execution_campaign_status,
                    advance_execution_campaign, retry_execution_campaign_case,
                    cancel_execution_campaign)
        if kind == 'import':
            from .campaign import (create_campaign, campaign_status, advance_campaign,
                                   retry_campaign_case, cancel_campaign)
            return create_campaign, campaign_status, advance_campaign, retry_campaign_case, cancel_campaign
        raise ValueError('Choose execution or import campaign mode.')

    def create(self, kind, request, output):
        create, _, _, _, _ = self._services(kind)
        root = Path(output).absolute()
        result = create(Path(request), root)
        self.campaign_path, self.campaign_kind = root, kind
        return result

    def open(self, kind, root):
        _, status, _, _, _ = self._services(kind)
        root = Path(root).absolute()
        result = status(root)
        # A failed open must not replace the prior selection.
        self.campaign_path, self.campaign_kind = root, kind
        return result

    def _selected(self):
        if self.campaign_path is None:
            raise ValueError('Open or create a campaign first.')
        return self.campaign_path, self._services(self.campaign_kind)

    def inspect(self):
        root, (_, status, _, _, _) = self._selected()
        return status(root)

    def advance(self, *, cancel=None, executable=None):
        root, (_, _, advance, _, _) = self._selected()
        if self.campaign_kind == 'execution':
            return advance(root, executable=executable, cancel=cancel)
        return advance(root, cancel=cancel)

    def retry(self, name, *, cancel=None):
        root, (_, _, _, retry, _) = self._selected()
        return retry(root, name, **({"cancel":cancel} if self.campaign_kind=="execution" else {}))

    def cancel_pending(self, *, cancel=None):
        root, (_, _, _, _, cancel_service) = self._selected()
        return cancel_service(root, **({'cancel':cancel} if self.campaign_kind=='execution' else {}))


def compare_or_study(kind, request, output):
    """Use explicit requests: the UI never infers units, tolerances or grids."""
    if kind == 'reference':
        from .reference_compare import compare_reference
        service = compare_reference
    elif kind == 'campaign':
        from .comparison import compare_campaign
        service = compare_campaign
    elif kind == 'three-grid':
        from .campaign_study import run_campaign_study
        service = run_campaign_study
    else:
        raise ValueError('Unknown comparison action.')
    return service(Path(request), Path(output))
