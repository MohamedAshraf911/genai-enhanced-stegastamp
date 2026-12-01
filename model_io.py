"""Load the existing SavedModel without changing its architecture."""

from pathlib import Path

import numpy as np


class WatermarkModel:
    def __init__(self, directory):
        directory = Path(directory)
        if not (directory / 'saved_model.pb').is_file():
            raise FileNotFoundError(
                f'No SavedModel at {directory}. A checkpoint prefix alone is not '
                'an exported inference model. See STUDENT_B_GUIDE.md.')
        from tf_compat import tf

        self.graph = tf.Graph()
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        self.session = tf.Session(graph=self.graph, config=config)
        try:
            with self.graph.as_default():
                metadata = tf.saved_model.loader.load(self.session, ['serve'], str(directory))
            signature = metadata.signature_def['serving_default']
            tensor = self.graph.get_tensor_by_name
            self.image = tensor(signature.inputs['image'].name)
            self.secret = tensor(signature.inputs['secret'].name)
            self.residual = tensor(signature.outputs['residual'].name)
            self.decoded = tensor(signature.outputs['decoded'].name)
            if self.image.shape.as_list()[1:] != [400, 400, 3]:
                raise ValueError('Expected a 400 x 400 RGB model.')
            if self.secret.shape.as_list()[-1] != 100:
                raise ValueError('Expected a 100-bit model; train with --secret_size 100.')
            if self.residual.shape.as_list()[1:] != [400, 400, 3]:
                raise ValueError('Expected a 400 x 400 RGB residual output.')
            if self.decoded.shape.as_list()[-1] != 100:
                raise ValueError('Expected 100 decoder output bits.')
        except Exception:
            self.close()
            raise

    def encode_residual(self, image, secret):
        return self.session.run(self.residual,
                                {self.image: [image], self.secret: [secret]})[0]

    def decode(self, image_uint8):
        image = np.asarray(image_uint8, dtype=np.float32) / 255.0
        return self.session.run(self.decoded, {self.image: [image]})[0]

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
