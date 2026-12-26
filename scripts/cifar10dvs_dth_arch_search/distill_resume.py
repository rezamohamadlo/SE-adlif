"""Resume the registered distillation queue after its ResNet optimizer startup error."""

import sys
from unittest.mock import patch

from torchvision.models.resnet import ResNet

from project_paths import local_path, portable_path
from . import distill


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        source = local_path('scripts/cifar10dvs_dth_arch_search/distill_resume.py')
        distill.engine.freeze(local_path(distill.OUTPUT) / 'OPTIMIZER_COMPATIBILITY.json', dict(
            script=portable_path(source), sha256=distill.engine.sha256(source),
            original_failure="TypeError: 'ResNet' object is not iterable",
            change='Expose ResNet child modules to the existing parameter grouping function. '
                   'The teacher has no temporal gains and keeps ordinary dimensional decay groups.'))
    with patch.object(ResNet, '__iter__', ResNet.children, create=True):
        distill.main(args)


if __name__ == '__main__':
    main()
