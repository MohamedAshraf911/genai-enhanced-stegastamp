"""Attach differentiable training paths to the restored community graph."""

from tf_compat import tf


def decoder_logits(model):
    if model.decoded.op.type != 'Round' or model.decoded.op.inputs[0].op.type != 'Sigmoid':
        raise ValueError('Expected binary decoder output Round(Sigmoid(logits)).')
    return model.decoded.op.inputs[0].op.inputs[0]


def decoder_parameter_groups(model, loss):
    """Keep only variables reachable from image-to-message loss, excluding encoder."""
    variables = model.graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)
    gradients = tf.gradients(loss, variables)
    pairs = [(g, v) for g, v in zip(gradients, variables) if g is not None]
    frozen = [v for g, v in zip(gradients, variables) if g is None]
    if not pairs or not frozen:
        raise ValueError('Expected distinct decoder and frozen encoder variable groups.')
    if any(v.name.startswith(('gen_secret', 'gen_encoder')) for _, v in pairs):
        raise ValueError('Encoder must not be trainable in cached attack adaptation.')
    return pairs, frozen


def decoder_on(model, image, name):
    """Reuse learned decoder variables while connecting a new image tensor."""
    logits = decoder_logits(model)
    graph_def = tf.graph_util.extract_sub_graph(model.graph.as_graph_def(), [logits.op.name])
    nodes = {node.name for node in graph_def.node}
    mapping = {model.image.name: image}
    for variable in model.graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES):
        if variable.op.name in nodes:
            mapping[variable.name] = (variable.handle if variable.op.type == 'VarHandleOp'
                                      else variable._ref())
    return tf.import_graph_def(graph_def, input_map=mapping,
                               return_elements=[logits.name], name=name)[0]


def perceptual_loss(reference, encoded, graph_path):
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(graph_path.read_bytes())
    inputs = [tf.transpose(image * 2 - 1, [0, 3, 1, 2]) for image in [reference, encoded]]
    distance = tf.import_graph_def(graph_def, input_map={'0:0': inputs[0], '1:0': inputs[1]},
                                  return_elements=[graph_def.node[-1].name + ':0'],
                                  name='finetune_lpips')[0]
    return tf.reduce_mean(distance)


def distort(image, quality, noise_std, resize_scale, blur_sigma):
    import utils

    side = tf.cast(tf.round(400 * resize_scale), tf.int32)
    small = tf.image.resize_images(image, [side, side], method=tf.image.ResizeMethod.BILINEAR)
    resized = tf.image.resize_images(small, [400, 400], method=tf.image.ResizeMethod.BILINEAR)
    resized.set_shape([None, 400, 400, 3])
    x = tf.cast(tf.range(-2, 3), tf.float32)
    kernel = tf.exp(-(x ** 2) / (2 * tf.maximum(blur_sigma, .001) ** 2))
    kernel = kernel / tf.reduce_sum(kernel)
    kernel = tf.tile(tf.reshape(kernel[:, None] * kernel[None, :], [5, 5, 1, 1]), [1, 1, 3, 1])
    blurred = tf.nn.depthwise_conv2d(tf.pad(resized, [[0, 0], [2, 2], [2, 2], [0, 0]],
                                           mode='REFLECT'), kernel, [1, 1, 1, 1], 'VALID')
    noisy = tf.clip_by_value(blurred + tf.random_normal(tf.shape(blurred), seed=101) * noise_std, 0, 1)
    factor = tf.where(quality < 50, 5000 / quality, 200 - quality * 2) / 100 + .0001
    return utils.jpeg_compress_decompress(noisy, factor=factor, rounding=utils.round_only_at_0)
