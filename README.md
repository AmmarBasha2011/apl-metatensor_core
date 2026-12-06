# مكتبة metatensor_core للغة APL

مكتبة metatensor للغة APL. كلمات عربية للغة APL تلف حزمة Python الحقيقية `metatensor`.

## التثبيت

```
عمار مكتبة تحميل metatensor_core
```

أو من داخل مشروعك:

```apl
استورد metatensor
```

## الاستخدام

المكتبة بتلف حزمة Python اسمها `metatensor`، فلازم تكون متسطبة:

```
pip install metatensor-core
```

## الكلمات اللي بتضيفها

**75 عنصراً عربياً** (الدوال: 74، الثوابت: 1).

| الكلمة | تقابل في Python | النوع |
|---|---|---|
| `ميتاتينسور_تينسور_بلوك` | `metatensor.TensorBlock` | دالة |
| `ميتاتينسور_تينسور_بلوك_أضف_جرادينت` | `metatensor.TensorBlock.add_gradient` | دالة |
| `ميتاتينسور_تينسور_بلوك_إلى` | `metatensor.TensorBlock.to` | دالة |
| `ميتاتينسور_تينسور_بلوك_اس_متس_بلوك_ت` | `metatensor.TensorBlock.as_mts_block_t` | دالة |
| `ميتاتينسور_تينسور_بلوك_انسخ` | `metatensor.TensorBlock.copy` | دالة |
| `ميتاتينسور_تينسور_بلوك_جرادينت` | `metatensor.TensorBlock.gradient` | دالة |
| `ميتاتينسور_تينسور_بلوك_جرادينتس` | `metatensor.TensorBlock.gradients` | دالة |
| `ميتاتينسور_تينسور_بلوك_جرادينتس_قائمة` | `metatensor.TensorBlock.gradients_list` | دالة |
| `ميتاتينسور_تينسور_بلوك_حمّل` | `metatensor.TensorBlock.load` | دالة |
| `ميتاتينسور_تينسور_بلوك_حمّل_بوفير` | `metatensor.TensorBlock.load_buffer` | دالة |
| `ميتاتينسور_تينسور_بلوك_ريليس` | `metatensor.TensorBlock.release` | دالة |
| `ميتاتينسور_تينسور_بلوك_ساف` | `metatensor.TensorBlock.save` | دالة |
| `ميتاتينسور_تينسور_بلوك_ساف_بوفير` | `metatensor.TensorBlock.save_buffer` | دالة |
| `ميتاتينسور_تينسور_بلوك_قيم_دلباك` | `metatensor.TensorBlock.values_dlpack` | دالة |
| `ميتاتينسور_تينسور_بلوك_ونساف_عرض_فروم_بتر` | `metatensor.TensorBlock.unsafe_view_from_ptr` | دالة |
| `ميتاتينسور_تينسور_بلوك_ونساف_فروم_بتر` | `metatensor.TensorBlock.unsafe_from_ptr` | دالة |
| `ميتاتينسور_تينسور_بلوك_يملك_جرادينت` | `metatensor.TensorBlock.has_gradient` | دالة |
| `ميتاتينسور_تينسور_طبّق` | `metatensor.TensorMap` | دالة |
| `ميتاتينسور_تينسور_طبّق_إلى` | `metatensor.TensorMap.to` | دالة |
| `ميتاتينسور_تينسور_طبّق_اس_متس_تينسورماب_ت` | `metatensor.TensorMap.as_mts_tensormap_t` | دالة |
| `ميتاتينسور_تينسور_طبّق_انسخ` | `metatensor.TensorMap.copy` | دالة |
| `ميتاتينسور_تينسور_طبّق_برينت` | `metatensor.TensorMap.print` | دالة |
| `ميتاتينسور_تينسور_طبّق_بلوك` | `metatensor.TensorMap.block` | دالة |
| `ميتاتينسور_تينسور_طبّق_بلوك_حسب_يد` | `metatensor.TensorMap.block_by_id` | دالة |
| `ميتاتينسور_تينسور_طبّق_بلوكس` | `metatensor.TensorMap.blocks` | دالة |
| `ميتاتينسور_تينسور_طبّق_بلوكس_حسب_يد` | `metatensor.TensorMap.blocks_by_id` | دالة |
| `ميتاتينسور_تينسور_طبّق_جلب_معلومات` | `metatensor.TensorMap.get_info` | دالة |
| `ميتاتينسور_تينسور_طبّق_حمّل` | `metatensor.TensorMap.load` | دالة |
| `ميتاتينسور_تينسور_طبّق_حمّل_بوفير` | `metatensor.TensorMap.load_buffer` | دالة |
| `ميتاتينسور_تينسور_طبّق_ريليس` | `metatensor.TensorMap.release` | دالة |
| `ميتاتينسور_تينسور_طبّق_ساف` | `metatensor.TensorMap.save` | دالة |
| `ميتاتينسور_تينسور_طبّق_ساف_بوفير` | `metatensor.TensorMap.save_buffer` | دالة |
| `ميتاتينسور_تينسور_طبّق_ضبط_معلومات` | `metatensor.TensorMap.set_info` | دالة |
| `ميتاتينسور_تينسور_طبّق_عناصر` | `metatensor.TensorMap.items` | دالة |
| `ميتاتينسور_تينسور_طبّق_كومبونينتس_إلى_بروبيرتيس` | `metatensor.TensorMap.components_to_properties` | دالة |
| `ميتاتينسور_تينسور_طبّق_معلومات` | `metatensor.TensorMap.info` | دالة |
| `ميتاتينسور_تينسور_طبّق_مفاتيح_إلى_بروبيرتيس` | `metatensor.TensorMap.keys_to_properties` | دالة |
| `ميتاتينسور_تينسور_طبّق_مفاتيح_إلى_سامبليس` | `metatensor.TensorMap.keys_to_samples` | دالة |
| `ميتاتينسور_تينسور_طبّق_ونساف_عرض_فروم_بتر` | `metatensor.TensorMap.unsafe_view_from_ptr` | دالة |
| `ميتاتينسور_تينسور_طبّق_ونساف_فروم_بتر` | `metatensor.TensorMap.unsafe_from_ptr` | دالة |
| `ميتاتينسور_لابيلس` | `metatensor.Labels` | دالة |
| `ميتاتينسور_لابيلس_أدرج` | `metatensor.Labels.insert` | دالة |
| `ميتاتينسور_لابيلس_ألحق` | `metatensor.Labels.append` | دالة |
| `ميتاتينسور_لابيلس_إلى` | `metatensor.Labels.to` | دالة |
| `ميتاتينسور_لابيلس_اتحاد` | `metatensor.Labels.union` | دالة |
| `ميتاتينسور_لابيلس_اتحاد_اند_مابينج` | `metatensor.Labels.union_and_mapping` | دالة |
| `ميتاتينسور_لابيلس_احذف` | `metatensor.Labels.remove` | دالة |
| `ميتاتينسور_لابيلس_اس_متس_لابيلس_ت` | `metatensor.Labels.as_mts_labels_t` | دالة |
| `ميتاتينسور_لابيلس_برينت` | `metatensor.Labels.print` | دالة |
| `ميتاتينسور_لابيلس_بوسيتيون` | `metatensor.Labels.position` | دالة |
| `ميتاتينسور_لابيلس_بيرموت` | `metatensor.Labels.permute` | دالة |
| `ميتاتينسور_لابيلس_تقاطع` | `metatensor.Labels.intersection` | دالة |
| `ميتاتينسور_لابيلس_تقاطع_اند_مابينج` | `metatensor.Labels.intersection_and_mapping` | دالة |
| `ميتاتينسور_لابيلس_حمّل` | `metatensor.Labels.load` | دالة |
| `ميتاتينسور_لابيلس_حمّل_بوفير` | `metatensor.Labels.load_buffer` | دالة |
| `ميتاتينسور_لابيلس_ريليس` | `metatensor.Labels.release` | دالة |
| `ميتاتينسور_لابيلس_رينام` | `metatensor.Labels.rename` | دالة |
| `ميتاتينسور_لابيلس_ساف` | `metatensor.Labels.save` | دالة |
| `ميتاتينسور_لابيلس_ساف_بوفير` | `metatensor.Labels.save_buffer` | دالة |
| `ميتاتينسور_لابيلس_سيليكت` | `metatensor.Labels.select` | دالة |
| `ميتاتينسور_لابيلس_سينجل` | `metatensor.Labels.single` | دالة |
| `ميتاتينسور_لابيلس_فرق` | `metatensor.Labels.difference` | دالة |
| `ميتاتينسور_لابيلس_فرق_اند_مابينج` | `metatensor.Labels.difference_and_mapping` | دالة |
| `ميتاتينسور_لابيلس_قيم_دلباك` | `metatensor.Labels.values_dlpack` | دالة |
| `ميتاتينسور_لابيلس_كولومن` | `metatensor.Labels.column` | دالة |
| `ميتاتينسور_لابيلس_مدى` | `metatensor.Labels.range` | دالة |
| `ميتاتينسور_لابيلس_ونساف_فروم_بتر` | `metatensor.Labels.unsafe_from_ptr` | دالة |
| `ميتاتينسور_لابيلس_يمبتي` | `metatensor.Labels.empty` | دالة |
| `ميتاتينسور_لابيلس_ينتري` | `metatensor.Labels.entry` | دالة |
| `ميتاتينسور_لابيلس_ينتري_2` | `metatensor.LabelsEntry` | دالة |
| `ميتاتينسور_لابيلس_ينتري_برينت` | `metatensor.LabelsEntry.print` | دالة |
| `ميتاتينسور_ميتاتينسور_خطأ` | `metatensor.MetatensorError` | دالة |
| `ميتاتينسور_يو_ساف` | `metatensor.io.save` | دالة |
| `ميتاتينسور_يو_ساف_بوفير` | `metatensor.io.save_buffer` | دالة |
| `ميتاتينسور_HAS_ميتاتينسور_وبيراتيونس` | `metatensor.HAS_METATENSOR_OPERATIONS` | ثابت |
