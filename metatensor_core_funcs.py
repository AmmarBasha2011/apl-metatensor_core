"""مولّد تلقائياً — مكتبة metatensor_core لـ APL.

مكتبة metatensor للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية metatensor، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

METATENSOR_CORE_FUNCS = {
    "ميتاتينسور_تينسور_بلوك": "metatensor.TensorBlock",
    "ميتاتينسور_تينسور_بلوك_أضف_جرادينت": "metatensor.TensorBlock.add_gradient",
    "ميتاتينسور_تينسور_بلوك_إلى": "metatensor.TensorBlock.to",
    "ميتاتينسور_تينسور_بلوك_اس_متس_بلوك_ت": "metatensor.TensorBlock.as_mts_block_t",
    "ميتاتينسور_تينسور_بلوك_انسخ": "metatensor.TensorBlock.copy",
    "ميتاتينسور_تينسور_بلوك_جرادينت": "metatensor.TensorBlock.gradient",
    "ميتاتينسور_تينسور_بلوك_جرادينتس": "metatensor.TensorBlock.gradients",
    "ميتاتينسور_تينسور_بلوك_جرادينتس_قائمة": "metatensor.TensorBlock.gradients_list",
    "ميتاتينسور_تينسور_بلوك_حمّل": "metatensor.TensorBlock.load",
    "ميتاتينسور_تينسور_بلوك_حمّل_بوفير": "metatensor.TensorBlock.load_buffer",
    "ميتاتينسور_تينسور_بلوك_ريليس": "metatensor.TensorBlock.release",
    "ميتاتينسور_تينسور_بلوك_ساف": "metatensor.TensorBlock.save",
    "ميتاتينسور_تينسور_بلوك_ساف_بوفير": "metatensor.TensorBlock.save_buffer",
    "ميتاتينسور_تينسور_بلوك_قيم_دلباك": "metatensor.TensorBlock.values_dlpack",
    "ميتاتينسور_تينسور_بلوك_ونساف_عرض_فروم_بتر": "metatensor.TensorBlock.unsafe_view_from_ptr",
    "ميتاتينسور_تينسور_بلوك_ونساف_فروم_بتر": "metatensor.TensorBlock.unsafe_from_ptr",
    "ميتاتينسور_تينسور_بلوك_يملك_جرادينت": "metatensor.TensorBlock.has_gradient",
    "ميتاتينسور_تينسور_طبّق": "metatensor.TensorMap",
    "ميتاتينسور_تينسور_طبّق_إلى": "metatensor.TensorMap.to",
    "ميتاتينسور_تينسور_طبّق_اس_متس_تينسورماب_ت": "metatensor.TensorMap.as_mts_tensormap_t",
    "ميتاتينسور_تينسور_طبّق_انسخ": "metatensor.TensorMap.copy",
    "ميتاتينسور_تينسور_طبّق_برينت": "metatensor.TensorMap.print",
    "ميتاتينسور_تينسور_طبّق_بلوك": "metatensor.TensorMap.block",
    "ميتاتينسور_تينسور_طبّق_بلوك_حسب_يد": "metatensor.TensorMap.block_by_id",
    "ميتاتينسور_تينسور_طبّق_بلوكس": "metatensor.TensorMap.blocks",
    "ميتاتينسور_تينسور_طبّق_بلوكس_حسب_يد": "metatensor.TensorMap.blocks_by_id",
    "ميتاتينسور_تينسور_طبّق_جلب_معلومات": "metatensor.TensorMap.get_info",
    "ميتاتينسور_تينسور_طبّق_حمّل": "metatensor.TensorMap.load",
    "ميتاتينسور_تينسور_طبّق_حمّل_بوفير": "metatensor.TensorMap.load_buffer",
    "ميتاتينسور_تينسور_طبّق_ريليس": "metatensor.TensorMap.release",
    "ميتاتينسور_تينسور_طبّق_ساف": "metatensor.TensorMap.save",
    "ميتاتينسور_تينسور_طبّق_ساف_بوفير": "metatensor.TensorMap.save_buffer",
    "ميتاتينسور_تينسور_طبّق_ضبط_معلومات": "metatensor.TensorMap.set_info",
    "ميتاتينسور_تينسور_طبّق_عناصر": "metatensor.TensorMap.items",
    "ميتاتينسور_تينسور_طبّق_كومبونينتس_إلى_بروبيرتيس": "metatensor.TensorMap.components_to_properties",
    "ميتاتينسور_تينسور_طبّق_معلومات": "metatensor.TensorMap.info",
    "ميتاتينسور_تينسور_طبّق_مفاتيح_إلى_بروبيرتيس": "metatensor.TensorMap.keys_to_properties",
    "ميتاتينسور_تينسور_طبّق_مفاتيح_إلى_سامبليس": "metatensor.TensorMap.keys_to_samples",
    "ميتاتينسور_تينسور_طبّق_ونساف_عرض_فروم_بتر": "metatensor.TensorMap.unsafe_view_from_ptr",
    "ميتاتينسور_تينسور_طبّق_ونساف_فروم_بتر": "metatensor.TensorMap.unsafe_from_ptr",
    "ميتاتينسور_لابيلس": "metatensor.Labels",
    "ميتاتينسور_لابيلس_أدرج": "metatensor.Labels.insert",
    "ميتاتينسور_لابيلس_ألحق": "metatensor.Labels.append",
    "ميتاتينسور_لابيلس_إلى": "metatensor.Labels.to",
    "ميتاتينسور_لابيلس_اتحاد": "metatensor.Labels.union",
    "ميتاتينسور_لابيلس_اتحاد_اند_مابينج": "metatensor.Labels.union_and_mapping",
    "ميتاتينسور_لابيلس_احذف": "metatensor.Labels.remove",
    "ميتاتينسور_لابيلس_اس_متس_لابيلس_ت": "metatensor.Labels.as_mts_labels_t",
    "ميتاتينسور_لابيلس_برينت": "metatensor.Labels.print",
    "ميتاتينسور_لابيلس_بوسيتيون": "metatensor.Labels.position",
    "ميتاتينسور_لابيلس_بيرموت": "metatensor.Labels.permute",
    "ميتاتينسور_لابيلس_تقاطع": "metatensor.Labels.intersection",
    "ميتاتينسور_لابيلس_تقاطع_اند_مابينج": "metatensor.Labels.intersection_and_mapping",
    "ميتاتينسور_لابيلس_حمّل": "metatensor.Labels.load",
    "ميتاتينسور_لابيلس_حمّل_بوفير": "metatensor.Labels.load_buffer",
    "ميتاتينسور_لابيلس_ريليس": "metatensor.Labels.release",
    "ميتاتينسور_لابيلس_رينام": "metatensor.Labels.rename",
    "ميتاتينسور_لابيلس_ساف": "metatensor.Labels.save",
    "ميتاتينسور_لابيلس_ساف_بوفير": "metatensor.Labels.save_buffer",
    "ميتاتينسور_لابيلس_سيليكت": "metatensor.Labels.select",
    "ميتاتينسور_لابيلس_سينجل": "metatensor.Labels.single",
    "ميتاتينسور_لابيلس_فرق": "metatensor.Labels.difference",
    "ميتاتينسور_لابيلس_فرق_اند_مابينج": "metatensor.Labels.difference_and_mapping",
    "ميتاتينسور_لابيلس_قيم_دلباك": "metatensor.Labels.values_dlpack",
    "ميتاتينسور_لابيلس_كولومن": "metatensor.Labels.column",
    "ميتاتينسور_لابيلس_مدى": "metatensor.Labels.range",
    "ميتاتينسور_لابيلس_ونساف_فروم_بتر": "metatensor.Labels.unsafe_from_ptr",
    "ميتاتينسور_لابيلس_يمبتي": "metatensor.Labels.empty",
    "ميتاتينسور_لابيلس_ينتري": "metatensor.Labels.entry",
    "ميتاتينسور_لابيلس_ينتري_2": "metatensor.LabelsEntry",
    "ميتاتينسور_لابيلس_ينتري_برينت": "metatensor.LabelsEntry.print",
    "ميتاتينسور_ميتاتينسور_خطأ": "metatensor.MetatensorError",
    "ميتاتينسور_يو_ساف": "metatensor.io.save",
    "ميتاتينسور_يو_ساف_بوفير": "metatensor.io.save_buffer",
}

METATENSOR_CORE_CONSTS = {
    "ميتاتينسور_HAS_ميتاتينسور_وبيراتيونس": "metatensor.HAS_METATENSOR_OPERATIONS",
}

IMPORT_MODULES = ['metatensor', 'metatensor.io']
IMPORT_CHECK = r"(?<![\w.])(?:metatensor)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

METATENSOR_CORE_HELP = [
    "# metatensor_core - مكتبة metatensor للغة APL",
]

_METATENSOR_CORE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _metatensor_core_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in METATENSOR_CORE_CONSTS:
        return METATENSOR_CORE_CONSTS[word]
    if word in METATENSOR_CORE_FUNCS:
        return METATENSOR_CORE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def METATENSOR_CORE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _METATENSOR_CORE_TOKEN.sub(_metatensor_core_replace, text)
