// This test drives the C ABI by hand, so it casts raw pointers on purpose.
#![allow(
    clippy::borrow_as_ptr,
    clippy::ptr_as_ptr,
    clippy::ptr_cast_constness,
    clippy::ref_as_ptr
)]

use pmmlruntime::ffi::{PmmlGetApi, PmmlLogLevel, PmmlValue};
use std::ffi::CString;
#[test]
fn ffi_iobinding_roundtrip() {
    unsafe {
        let api = &*PmmlGetApi(1);
        assert_eq!(api.version, 1);
        let log_id = CString::new("test").unwrap();
        let mut env: *mut pmmlruntime::ffi::PmmlEnv = std::ptr::null_mut();
        assert!(
            (api.CreateEnv.unwrap())(PmmlLogLevel::Warning, log_id.as_ptr(), &mut env).is_null()
        );
        let bytes = std::fs::read("bench/pmml/DecisionTreeIris.pmml")
            .or_else(|_| std::fs::read("../../bench/pmml/DecisionTreeIris.pmml"))
            .unwrap();
        let mut sess: *mut pmmlruntime::ffi::PmmlSession = std::ptr::null_mut();
        assert!((api.CreateSessionFromArray.unwrap())(
            env as *const _,
            bytes.as_ptr() as *const _,
            bytes.len(),
            std::ptr::null(),
            &mut sess
        )
        .is_null());
        let mut b: *mut pmmlruntime::ffi::PmmlIoBinding = std::ptr::null_mut();
        assert!((api.CreateIoBinding.unwrap())(sess, &mut b).is_null());
        let k = CString::new("Petal.Length").unwrap();
        let v = PmmlValue::continuous(1.4);
        assert!((api.BindInput.unwrap())(b, k.as_ptr(), v).is_null());
        let ko = CString::new("predictedValue").unwrap();
        assert!((api.BindOutput.unwrap())(b, ko.as_ptr()).is_null());
        assert!((api.RunWithBinding.unwrap())(sess, std::ptr::null(), b).is_null());
        let mut out = [PmmlValue::missing(); 4];
        let mut n = out.len();
        assert!((api.CopyBindingOutputsToCpu.unwrap())(b, out.as_mut_ptr(), &mut n).is_null());
        assert!(n >= 1);
        (api.ReleaseIoBinding.unwrap())(b);
        (api.ReleaseSession.unwrap())(sess);
        (api.ReleaseEnv.unwrap())(env);
    }
}

#[test]
fn ffi_runbatch_rowcount() {
    unsafe {
        let api = &*pmmlruntime::ffi::PmmlGetApi(1);
        let log_id = std::ffi::CString::new("test").unwrap();
        let mut env: *mut pmmlruntime::ffi::PmmlEnv = std::ptr::null_mut();
        assert!((api.CreateEnv.unwrap())(
            pmmlruntime::ffi::PmmlLogLevel::Warning,
            log_id.as_ptr(),
            &mut env
        )
        .is_null());
        let bytes = std::fs::read("bench/pmml/DecisionTreeIris.pmml")
            .or_else(|_| std::fs::read("../../bench/pmml/DecisionTreeIris.pmml"))
            .unwrap();
        let mut sess: *mut pmmlruntime::ffi::PmmlSession = std::ptr::null_mut();
        assert!((api.CreateSessionFromArray.unwrap())(
            env as *const _,
            bytes.as_ptr() as *const _,
            bytes.len(),
            std::ptr::null(),
            &mut sess
        )
        .is_null());
        let n0 = std::ffi::CString::new("Petal.Length").unwrap();
        let in_names = [n0.as_ptr()];
        let flat = [
            pmmlruntime::ffi::PmmlValue::continuous(1.4),
            pmmlruntime::ffi::PmmlValue::continuous(6.0),
        ];
        let mut out = [pmmlruntime::ffi::PmmlValue::missing(); 4];
        let mut cap = out.len();
        assert!((api.RunBatch.unwrap())(
            sess,
            std::ptr::null(),
            in_names.as_ptr(),
            flat.as_ptr(),
            2,
            1,
            out.as_mut_ptr(),
            &mut cap
        )
        .is_null());
        assert_eq!(cap, 2);
        (api.ReleaseSession.unwrap())(sess);
        (api.ReleaseEnv.unwrap())(env);
    }
}

#[test]
fn ffi_runarrow_null_guard() {
    unsafe {
        let api = &*pmmlruntime::ffi::PmmlGetApi(1);
        let s = (api.RunArrow.unwrap())(
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert!(!s.is_null());
        assert_eq!(
            pmmlruntime::ffi::PmmlGetErrorCode(s),
            pmmlruntime::ffi::PmmlErrorCode::InvalidArgument
        );
        pmmlruntime::ffi::PmmlReleaseStatus(s);
    }
}

fn iris_session(
    api: &pmmlruntime::ffi::PmmlApi,
) -> (
    *mut pmmlruntime::ffi::PmmlEnv,
    *mut pmmlruntime::ffi::PmmlSession,
) {
    unsafe {
        let log_id = CString::new("test").unwrap();
        let mut env: *mut pmmlruntime::ffi::PmmlEnv = std::ptr::null_mut();
        assert!((api.CreateEnv.unwrap())(
            pmmlruntime::ffi::PmmlLogLevel::Warning,
            log_id.as_ptr(),
            &mut env
        )
        .is_null());
        let bytes = std::fs::read("bench/pmml/DecisionTreeIris.pmml")
            .or_else(|_| std::fs::read("../../bench/pmml/DecisionTreeIris.pmml"))
            .unwrap();
        let mut sess: *mut pmmlruntime::ffi::PmmlSession = std::ptr::null_mut();
        assert!((api.CreateSessionFromArray.unwrap())(
            env as *const _,
            bytes.as_ptr() as *const _,
            bytes.len(),
            std::ptr::null(),
            &mut sess
        )
        .is_null());
        (env, sess)
    }
}

fn release_session(
    api: &pmmlruntime::ffi::PmmlApi,
    env: *mut pmmlruntime::ffi::PmmlEnv,
    sess: *mut pmmlruntime::ffi::PmmlSession,
) {
    unsafe {
        (api.ReleaseSession.unwrap())(sess);
        (api.ReleaseEnv.unwrap())(env);
    }
}

fn export_batch(
    batch: &arrow::record_batch::RecordBatch,
) -> (arrow::ffi::FFI_ArrowArray, arrow::ffi::FFI_ArrowSchema) {
    use arrow::array::{Array, StructArray};
    let struct_array = StructArray::from(batch.clone());
    let data = struct_array.to_data();
    let ffi_array = arrow::ffi::FFI_ArrowArray::new(&data);
    let ffi_schema = arrow::ffi::FFI_ArrowSchema::try_from(batch.schema().as_ref()).unwrap();
    (ffi_array, ffi_schema)
}

fn import_batch(
    array: arrow::ffi::FFI_ArrowArray,
    schema: &arrow::ffi::FFI_ArrowSchema,
) -> arrow::record_batch::RecordBatch {
    use arrow::array::StructArray;
    use arrow::datatypes::Schema;
    let mut data = unsafe { arrow::ffi::from_ffi(array, schema) }.unwrap();
    data.align_buffers();
    let row_count = data.len();
    let out_schema = std::sync::Arc::new(Schema::try_from(schema).unwrap());
    let struct_array = StructArray::from(data);
    let (_fields, columns, nulls) = struct_array.into_parts();
    assert!(nulls.is_none_or(|n| n.null_count() == 0));
    let options =
        arrow::record_batch::RecordBatchOptions::default().with_row_count(Some(row_count));
    arrow::record_batch::RecordBatch::try_new_with_options(out_schema, columns, &options).unwrap()
}

fn iris_batch() -> arrow::record_batch::RecordBatch {
    use arrow::array::Float64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    let schema = std::sync::Arc::new(Schema::new(vec![
        Field::new("Petal.Length", DataType::Float64, true),
        Field::new("Petal.Width", DataType::Float64, true),
    ]));
    arrow::record_batch::RecordBatch::try_new(
        schema,
        vec![
            std::sync::Arc::new(Float64Array::from(vec![Some(1.4), Some(6.0)])) as _,
            std::sync::Arc::new(Float64Array::from(vec![Some(0.2), Some(2.5)])) as _,
        ],
    )
    .unwrap()
}

#[test]
fn ffi_api_versions() {
    unsafe {
        assert_eq!((*pmmlruntime::ffi::PmmlGetApi(1)).version, 1);
        assert_eq!((*pmmlruntime::ffi::PmmlGetApi(2)).version, 2);
        assert!(pmmlruntime::ffi::PmmlGetApi(0).is_null());
        assert!(pmmlruntime::ffi::PmmlGetApi(3).is_null());
    }
}

#[test]
fn ffi_runbatchex_multi_out() {
    unsafe {
        let api = &*pmmlruntime::ffi::PmmlGetApi(2);
        assert_eq!(api.version, 2);
        assert!(api.RunBatchEx.is_some());
        assert!(api.SessionGetSymbolString.is_some());
        let (env, sess) = iris_session(api);
        let n0 = CString::new("Petal.Length").unwrap();
        let n1 = CString::new("Petal.Width").unwrap();
        let in_names = [n0.as_ptr(), n1.as_ptr()];
        let flat = [
            PmmlValue::continuous(1.4),
            PmmlValue::continuous(0.2),
            PmmlValue::continuous(6.0),
            PmmlValue::continuous(2.5),
        ];
        let o0 = CString::new("predictedValue").unwrap();
        let o1 = CString::new("probability(setosa)").unwrap();
        let out_names = [o0.as_ptr(), o1.as_ptr()];
        let mut out = [PmmlValue::missing(); 4];
        let mut cells = 1usize; // too small on purpose
        let status = (api.RunBatchEx.unwrap())(
            sess,
            std::ptr::null(),
            in_names.as_ptr(),
            2,
            flat.as_ptr(),
            2,
            2,
            out_names.as_ptr(),
            2,
            out.as_mut_ptr(),
            &mut cells,
        );
        assert!(!status.is_null());
        assert_eq!(
            pmmlruntime::ffi::PmmlGetErrorCode(status),
            pmmlruntime::ffi::PmmlErrorCode::InvalidArgument
        );
        pmmlruntime::ffi::PmmlReleaseStatus(status);

        cells = out.len();
        assert!((api.RunBatchEx.unwrap())(
            sess,
            std::ptr::null(),
            in_names.as_ptr(),
            2,
            flat.as_ptr(),
            2,
            2,
            out_names.as_ptr(),
            2,
            out.as_mut_ptr(),
            &mut cells,
        )
        .is_null());
        assert_eq!(cells, 4); // 2 rows x 2 outputs
                              // Row-major: [r0.predicted, r0.prob(setosa), r1.predicted, r1.prob(setosa)]
        assert_eq!(out[0].tag, pmmlruntime::ffi::PmmlValueTag::Discrete);
        assert_eq!(out[1].tag, pmmlruntime::ffi::PmmlValueTag::Continuous);
        assert_eq!(out[2].tag, pmmlruntime::ffi::PmmlValueTag::Discrete);
        assert_eq!(out[3].tag, pmmlruntime::ffi::PmmlValueTag::Continuous);
        let mut sym: *const std::os::raw::c_char = std::ptr::null();
        assert!((api.SessionGetSymbolString.unwrap())(
            sess as *const _,
            out[0].data.discrete,
            &mut sym
        )
        .is_null());
        assert_eq!(std::ffi::CStr::from_ptr(sym).to_str().unwrap(), "setosa");
        assert!((api.SessionGetSymbolString.unwrap())(
            sess as *const _,
            out[2].data.discrete,
            &mut sym
        )
        .is_null());
        assert_eq!(std::ffi::CStr::from_ptr(sym).to_str().unwrap(), "virginica");
        release_session(api, env, sess);
    }
}

#[test]
fn ffi_get_symbol_string() {
    unsafe {
        let api = &*pmmlruntime::ffi::PmmlGetApi(2);
        let (env, sess) = iris_session(api);
        let name = CString::new("setosa").unwrap();
        let mut sid = 0u32;
        let mut found = 0i32;
        assert!((api.SessionGetSymbolId.unwrap())(
            sess as *const _,
            name.as_ptr(),
            &mut sid,
            &mut found
        )
        .is_null());
        assert_eq!(found, 1);
        let mut out: *const std::os::raw::c_char = std::ptr::null();
        assert!((api.SessionGetSymbolString.unwrap())(sess as *const _, sid, &mut out).is_null());
        assert!(!out.is_null());
        assert_eq!(std::ffi::CStr::from_ptr(out).to_str().unwrap(), "setosa");

        let status = (api.SessionGetSymbolString.unwrap())(sess as *const _, u32::MAX, &mut out);
        assert!(!status.is_null());
        assert_eq!(
            pmmlruntime::ffi::PmmlGetErrorCode(status),
            pmmlruntime::ffi::PmmlErrorCode::InvalidArgument
        );
        assert!(out.is_null());
        pmmlruntime::ffi::PmmlReleaseStatus(status);
        release_session(api, env, sess);
    }
}

#[test]
fn ffi_append_provider_reject() {
    unsafe {
        let api = &*pmmlruntime::ffi::PmmlGetApi(2);
        let mut opts: *mut pmmlruntime::ffi::PmmlSessionOptions = std::ptr::null_mut();
        assert!((api.CreateSessionOptions.unwrap())(&mut opts).is_null());
        let gpu = CString::new("GPU").unwrap();
        let status = (api.AppendExecutionProvider.unwrap())(
            opts,
            gpu.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        assert!(!status.is_null());
        assert_eq!(
            pmmlruntime::ffi::PmmlGetErrorCode(status),
            pmmlruntime::ffi::PmmlErrorCode::InvalidArgument
        );
        let msg = std::ffi::CStr::from_ptr(pmmlruntime::ffi::PmmlGetErrorMessage(status))
            .to_str()
            .unwrap();
        assert!(msg.contains("unknown execution provider"), "{msg}");
        assert!(msg.contains("(available: CPU)"), "{msg}");
        pmmlruntime::ffi::PmmlReleaseStatus(status);

        let cpu = CString::new("CPU").unwrap();
        assert!((api.AppendExecutionProvider.unwrap())(
            opts,
            cpu.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
        .is_null());
        (api.ReleaseSessionOptions.unwrap())(opts);
    }
}

#[test]
fn ffi_arrow_loopback() {
    unsafe {
        use arrow::array::StringArray;
        let api = &*pmmlruntime::ffi::PmmlGetApi(2);
        let (env, sess) = iris_session(api);
        let batch = iris_batch();
        let (in_array, in_schema) = export_batch(&batch);
        let mut out_array = arrow::ffi::FFI_ArrowArray::empty();
        let mut out_schema = arrow::ffi::FFI_ArrowSchema::empty();
        assert!((api.RunArrow.unwrap())(
            sess,
            std::ptr::null(),
            &in_array as *const arrow::ffi::FFI_ArrowArray as *const pmmlruntime::ffi::ArrowArray,
            &in_schema as *const arrow::ffi::FFI_ArrowSchema
                as *const pmmlruntime::ffi::ArrowSchema,
            &mut out_array as *mut arrow::ffi::FFI_ArrowArray as *mut pmmlruntime::ffi::ArrowArray,
            &mut out_schema as *mut arrow::ffi::FFI_ArrowSchema
                as *mut pmmlruntime::ffi::ArrowSchema,
        )
        .is_null());
        // Input array was moved (release cleared by the import).
        assert!(in_array.is_released());
        let ffi_out = arrow::ffi::FFI_ArrowArray::from_raw(&mut out_array);
        let out_batch = import_batch(ffi_out, &out_schema);
        assert_eq!(out_batch.num_rows(), 2);
        let pred_idx = out_batch
            .schema()
            .fields()
            .iter()
            .position(|f| f.name() == "predictedValue")
            .expect("predictedValue column");
        let col = out_batch.column(pred_idx);
        assert_eq!(col.data_type(), &arrow::datatypes::DataType::Utf8);
        let arr = col.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(arr.value(0), "setosa");
        assert_eq!(arr.value(1), "virginica");
        release_session(api, env, sess);
    }
}

#[test]
fn ffi_copy_binding_multi_row() {
    unsafe {
        let api = &*pmmlruntime::ffi::PmmlGetApi(2);
        let (env, sess) = iris_session(api);
        let mut b: *mut pmmlruntime::ffi::PmmlIoBinding = std::ptr::null_mut();
        assert!((api.CreateIoBinding.unwrap())(sess, &mut b).is_null());
        let batch = iris_batch();
        let (in_array, in_schema) = export_batch(&batch);
        let name = CString::new("input").unwrap();
        assert!((api.BindInputArrow.unwrap())(
            b,
            name.as_ptr(),
            &in_array as *const arrow::ffi::FFI_ArrowArray as *const pmmlruntime::ffi::ArrowArray,
            &in_schema as *const arrow::ffi::FFI_ArrowSchema
                as *const pmmlruntime::ffi::ArrowSchema,
        )
        .is_null());
        assert!(in_array.is_released());
        let ko = CString::new("predictedValue").unwrap();
        assert!((api.BindOutput.unwrap())(b, ko.as_ptr()).is_null());
        assert!((api.RunWithBinding.unwrap())(sess, std::ptr::null(), b).is_null());
        let mut out = [PmmlValue::missing(); 4];
        let mut n = out.len();
        assert!((api.CopyBindingOutputsToCpu.unwrap())(b, out.as_mut_ptr(), &mut n).is_null());
        assert_eq!(n, 2); // 2 Arrow rows x 1 bound output
        assert_eq!(out[0].tag, pmmlruntime::ffi::PmmlValueTag::Discrete);
        assert_eq!(out[1].tag, pmmlruntime::ffi::PmmlValueTag::Discrete);
        let mut sym: *const std::os::raw::c_char = std::ptr::null();
        assert!((api.SessionGetSymbolString.unwrap())(
            sess as *const _,
            out[1].data.discrete,
            &mut sym
        )
        .is_null());
        assert_eq!(std::ffi::CStr::from_ptr(sym).to_str().unwrap(), "virginica");
        (api.ReleaseIoBinding.unwrap())(b);
        release_session(api, env, sess);
    }
}
