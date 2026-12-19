from models import adapter_for


def construct_question(obj_pairs, query_obj, model_config, images=None):
    """Build the in-context prompt in the format of the model family (see `models/`)."""
    return adapter_for(model_config).construct_question(obj_pairs, query_obj, images=images)
